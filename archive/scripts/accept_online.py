"""B3 online acceptance (PLAN.md B3): real speculative rounds from BF16-trace prefixes.

For each committed trace in --traces (tokens.jsonl joined with records.jsonl from an A2 BF16 run) and each prefix
length in --prefixes (generated tokens kept; the prompt is always included), continue generation speculatively for
--rounds rounds with every requested draft. Exactness holds for continuations, so each segment yields unbiased round
statistics at its context lengths.

Bookkeeping (Codex B3 review): the run config is frozen in <out>/run_config.json (a different config refuses to
resume); each (trace, prefix, draft) segment is ONE atomic file <out>/segments/<id>.json holding its identity, derived
seed, round records and generated tokens; resume = the file exists. Models load at the manifest-pinned revision.

Usage:
  uv run --project code/envs/hf python code/scripts/accept_online.py --traces results/A/pilot_vllm_bf16 \
      --drafts sparse,quant:gptq-w4g128,combined:gptq-w4g128 --prefixes 0,2048,8192 --rounds 48 --k 8 --out results/B/online_pilot
"""

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FP = Path(__file__).resolve().parents[2]


def load_traces(run_dir: Path, max_traces: int):
    from qspec.runio import read_jsonl_tolerant
    toks, ti = read_jsonl_tolerant(run_dir / "tokens.jsonl")
    recs, ri = read_jsonl_tolerant(run_dir / "records.jsonl")
    committed = {(r["problem_id"], r["dataset"], r["sample_idx"], r["quant"]) for r in recs}
    out = [t for t in toks if (t["problem_id"], t["dataset"], t["sample_idx"], t["quant"]) in committed]
    return out[:max_traces], dict(tokens_rows=len(toks), committed=len(out),
                                  incomplete_tail=ti["incomplete_tail"] or ri["incomplete_tail"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--models-dir", default=str(FP / "models"))
    ap.add_argument("--traces", required=True, help="A2 run directory (tokens.jsonl + records.jsonl)")
    ap.add_argument("--drafts", default="sparse,quant:gptq-w4g128,combined:gptq-w4g128")
    ap.add_argument("--prefixes", default="0,2048,8192")
    ap.add_argument("--rounds", type=int, default=48)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--budget", type=float, default=0.05)
    ap.add_argument("--min-budget", type=int, default=128)
    ap.add_argument("--max-traces", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-budget-s", type=float, default=2700)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from qspec.runio import freeze_config, atomic_write_json, obs_id, manifest_revision, file_fingerprint, trace_hash
    out = Path(a.out)
    rev = manifest_revision(a.model)
    parent = json.loads((Path(a.traces) / "config.json").read_text())
    pexp = parent.get("experiment", parent)
    if pexp.get("quant") != "bf16" or pexp.get("model") != a.model or pexp.get("model_revision") != rev:
        raise SystemExit(f"trace source is not a BF16 {a.model}@{rev} run: {pexp.get('quant')}, {pexp.get('model')}, "
                         f"{pexp.get('model_revision')}")
    cfg = dict(model=a.model, model_revision=rev, traces=str(Path(a.traces).resolve()),
               traces_config_fingerprint=file_fingerprint(Path(a.traces) / "config.json"), drafts=a.drafts,
               prefixes=a.prefixes, rounds=a.rounds, k=a.k, budget=a.budget, min_budget=a.min_budget, seed=a.seed,
               sampling=dict(temperature=0.6, top_p=0.95, top_k=20), quant_exports={})
    for dspec in a.drafts.split(","):
        bits = dspec.partition(":")[2]
        if bits:
            p = Path(a.models_dir) / a.model.split("/")[-1] / bits / "dense_bf16"
            cfg["quant_exports"][bits] = dict(path=str(p), fingerprint=file_fingerprint(p / "model.safetensors"))
    freeze_config(out, cfg)

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from qspec_archive.drafts import Sampling, make_draft, speculative_generate, load_dense_quant
    from qspec_archive.sparse_attn import SparseConfig

    traces, cov = load_traces(Path(a.traces), a.max_traces)
    print(json.dumps({"trace_coverage": cov}), flush=True)
    if not traces:
        raise SystemExit("no committed traces yet")
    tok = AutoTokenizer.from_pretrained(a.model, revision=rev)
    from transformers import GenerationConfig
    eos = tuple(GenerationConfig.from_pretrained(a.model, revision=rev).eos_token_id)   # {151645, 151643}
    target = AutoModelForCausalLM.from_pretrained(a.model, revision=rev, dtype=torch.bfloat16).to("cuda").eval()
    qms = {}
    sampling = Sampling()
    scfg = SparseConfig(budget_ratio=a.budget, num_min_budget=a.min_budget)
    commit = os.popen(f"git -C {FP / 'code'} rev-parse --short HEAD").read().strip()
    t_start = time.time()
    planned = done = 0
    for tr in traces:
        pid, ds, sidx = tr["problem_id"], tr["dataset"], tr.get("sample_idx", 0)
        prompt, outp = tr["prompt_token_ids"], tr["output_token_ids"]
        for P in [int(x) for x in a.prefixes.split(",")]:
            if P > len(outp) - 1:
                continue                      # trace too short: cell reported missing
            for dspec in a.drafts.split(","):
                name, _, bits = dspec.partition(":"); bits = bits or "bf16"
                planned += 1
                th = trace_hash(tr)
                sid = obs_id(pid, ds, sidx, P, name, bits)
                path = out / "segments" / f"{sid}.json"
                if path.exists():
                    old = json.loads(path.read_text())
                    if old.get("trace_hash") != th:   # fail closed: legacy segments must be backfilled once
                        raise SystemExit(f"segment {sid} ({pid}) has missing/mismatched trace_hash; run "
                                         f"scripts/backfill_trace_hash.py or remove it")
                    done += 1; continue
                if a.time_budget_s and time.time() - t_start > a.time_budget_s:
                    print("time budget reached; resubmit to continue", flush=True); return
                if name != "sparse" and bits not in qms:
                    qms[bits] = load_dense_quant(cfg["quant_exports"][bits]["path"], a.model)
                d = make_draft(name, target, qms.get(bits))
                seed = zlib.crc32(f"{a.seed}|{pid}|{sidx}|{P}|{name}|{bits}".encode())
                g = torch.Generator().manual_seed(seed)
                ids = prompt + outp[:P]
                torch.cuda.synchronize(); t0 = time.time()
                res = speculative_generate(target, d, ids, k=a.k, max_new_tokens=a.rounds * (a.k + 1),
                                           sampling=sampling, gen=g, eos_ids=eos,
                                           sparse_cfg=scfg if d.sparse else None, max_rounds=a.rounds)
                torch.cuda.synchronize(); dt = time.time() - t0
                seg = dict(segment_id=sid, trace_hash=th, problem_id=pid, dataset=ds, sample_idx=sidx, prefix=P,
                           context_start=len(ids), draft=name, bits=bits, k=a.k,
                           budget=a.budget if d.sparse else 1.0, min_budget=a.min_budget if d.sparse else None,
                           derived_seed=seed, code_commit=commit, engine_version=transformers.__version__,
                           model_revision=rev, rounds=res.rounds, n_rounds=len(res.rounds),
                           appended=sum(r["n_appended"] for r in res.rounds), terminal=res.terminal_reason,
                           tokens=res.tokens, seconds=dt)
                atomic_write_json(path, seg)
                done += 1
                print(json.dumps({k: seg[k] for k in ("problem_id", "prefix", "draft", "bits", "n_rounds", "appended",
                                                      "seconds")}), flush=True)
    atomic_write_json(out / "coverage.json", dict(planned=planned, done=done, traces=cov))
    if done == planned and planned > 0 and cov["committed"] >= 30:
        (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
