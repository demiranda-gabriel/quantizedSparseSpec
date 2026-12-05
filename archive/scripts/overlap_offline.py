"""B3 offline overlap (diagnostic only): beta_t = sum_x min(p_t, q_t) along committed BF16 traces, per draft.

Bookkeeping (Codex B3 review): frozen run config, parent A2 validation (BF16 / model / manifest revision), one atomic
file per (trace, draft) in <out>/traces/<id>.json with full identity (problem, dataset, sample_idx, draft, bits, k,
budget) and the trace hash; resume verifies identity and hash. Offline overlap uses a fixed teacher-forced round grid
(refresh every k tokens) and is NOT a live k-proposal run; decisions use online E[R] only.

Usage: uv run --project code/envs/hf python code/scripts/overlap_offline.py --traces results/A/pilot_vllm_bf16 \
          --drafts sparse,quant:gptq-w4g128,combined:gptq-w4g128 --k 8 --out results/B/overlap_pilot
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FP = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--models-dir", default=str(FP / "models"))
    ap.add_argument("--traces", required=True, help="A2 BF16 run directory (tokens.jsonl + records.jsonl)")
    ap.add_argument("--drafts", default="sparse,quant:gptq-w4g128,combined:gptq-w4g128")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--budget", type=float, default=0.05)
    ap.add_argument("--min-budget", type=int, default=128)
    ap.add_argument("--max-traces", type=int, default=1000)
    ap.add_argument("--time-budget-s", type=float, default=2700)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.k <= 0 or not (0 < a.budget <= 1) or a.min_budget <= 0:
        raise SystemExit("invalid k / budget / min-budget")

    from qspec.runio import (freeze_config, atomic_write_json, obs_id, manifest_revision, file_fingerprint,
                             read_jsonl_tolerant, trace_hash)
    out = Path(a.out)
    rev = manifest_revision(a.model)
    parent = json.loads((Path(a.traces) / "config.json").read_text())
    pexp = parent.get("experiment", parent)
    if pexp.get("quant") != "bf16" or pexp.get("model") != a.model or pexp.get("model_revision") != rev:
        raise SystemExit(f"trace source is not a BF16 {a.model}@{rev} run")
    exports = {}
    for d in a.drafts.split(","):
        bits = d.partition(":")[2]
        if bits:
            p = Path(a.models_dir) / a.model.split("/")[-1] / bits / "dense_bf16"
            exports[bits] = dict(path=str(p), fingerprint=file_fingerprint(p / "model.safetensors"))
    freeze_config(out, dict(model=a.model, model_revision=rev, traces=str(Path(a.traces).resolve()),
                            traces_config_fingerprint=file_fingerprint(Path(a.traces) / "config.json"),
                            drafts=a.drafts, k=a.k, budget=a.budget, min_budget=a.min_budget, quant_exports=exports,
                            sampling=dict(temperature=0.6, top_p=0.95, top_k=20),
                            grid="fixed teacher-forced rounds of k; refresh_tokens=k; diagnostic only"))

    import torch
    import transformers
    from transformers import AutoModelForCausalLM
    from qspec_archive.drafts import Sampling, load_dense_quant
    from qspec_archive.offline import OfflineCfg, overlap_along_trace

    toks, _ = read_jsonl_tolerant(Path(a.traces) / "tokens.jsonl")
    recs, _ = read_jsonl_tolerant(Path(a.traces) / "records.jsonl")
    committed = {(r["problem_id"], r["dataset"], r["sample_idx"], r["quant"]) for r in recs}
    traces = [t for t in toks if (t["problem_id"], t["dataset"], t["sample_idx"], t["quant"]) in committed
              and t["quant"] == "bf16"][: a.max_traces]
    target = AutoModelForCausalLM.from_pretrained(a.model, revision=rev, dtype=torch.bfloat16).to("cuda").eval()
    qms = {}
    commit = os.popen(f"git -C {FP / 'code'} rev-parse --short HEAD").read().strip()
    t0 = time.time()
    planned = done = 0
    for tr in traces:
        th = trace_hash(tr)
        ids = tr["prompt_token_ids"] + tr["output_token_ids"]
        P = len(tr["prompt_token_ids"])
        for dspec in a.drafts.split(","):
            name, _, bits = dspec.partition(":"); bits = bits or "bf16"
            planned += 1
            oid = obs_id(tr["problem_id"], tr["dataset"], tr["sample_idx"], name, bits, a.k, a.budget)
            path = out / "traces" / f"{oid}.json"
            if path.exists():
                old = json.loads(path.read_text())
                exp = dict(obs_id=oid, trace_hash=th, problem_id=tr["problem_id"], dataset=tr["dataset"],
                           sample_idx=tr["sample_idx"], draft=name, bits=bits, k=a.k, model_revision=rev)
                bad = {k: (old.get(k), v) for k, v in exp.items() if old.get(k) != v}
                n = len(old.get("beta", []))
                if bad or n == 0 or any(len(old.get(x, [])) != n for x in ("target_entropy", "token_id", "context_len")):
                    raise SystemExit(f"{path.name}: existing observation does not match the plan {bad}; refusing")
                done += 1; continue
            if a.time_budget_s and time.time() - t0 > a.time_budget_s:
                print("time budget reached; resubmit to continue", flush=True); return
            if name == "sparse":
                dm = target
            else:
                if bits not in qms:
                    qms[bits] = load_dense_quant(exports[bits]["path"], a.model)
                dm = qms[bits]
            cfg = OfflineCfg(k=a.k, sparse=name != "quant", budget_ratio=a.budget, num_min_budget=a.min_budget)
            r = overlap_along_trace(target, dm, ids, P, cfg, Sampling())
            atomic_write_json(path, dict(obs_id=oid, trace_hash=th, problem_id=tr["problem_id"], dataset=tr["dataset"],
                                         sample_idx=tr["sample_idx"], draft=name, bits=bits, k=a.k,
                                         budget=a.budget if cfg.sparse else 1.0, model_revision=rev,
                                         code_commit=commit, engine_version=transformers.__version__,
                                         start_pos=P, **r))
            done += 1
            b = r["beta"]
            print(json.dumps(dict(problem_id=tr["problem_id"], draft=name, bits=bits, n=len(b),
                                  mean_beta=round(sum(b) / max(1, len(b)), 4))), flush=True)
            torch.cuda.empty_cache()
    atomic_write_json(out / "coverage.json", dict(planned=planned, done=done))
    if planned and done == planned:
        (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
