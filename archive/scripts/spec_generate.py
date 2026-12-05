"""B3 sampled-quality gate (Codex B3 review): FULL speculative generations with the same prompt, cap and EOS as the
target-only arm, no max_rounds, graded with the shared grader. The target-only control is the "target" arm of this same
script (qspec_archive.drafts.target_generate, same HF backend). Never compare with fixed-round segment lengths.

Prompts come from the committed A2 BF16 pilot (identical native prompt token ids); gold answers from qspec.data.
One atomic file per (problem, draft) in <out>/samples/; frozen run config; re-entrant.
Usage: uv run --project code/envs/hf python code/scripts/spec_generate.py --draft combined:gptq-w4g128 \
          --out results/B/quality_smoke_combined_gptq-w4g128     (arms: target | sparse | quant:<bits> | combined:<bits>)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--traces", default=str(FP / "results/A/pilot_vllm_bf16"))
    ap.add_argument("--draft", required=True, help="target | sparse | quant:<bits> | combined:<bits>")
    ap.add_argument("--problem-ids", default="math500:test/algebra/2789.json,math500:test/algebra/1547.json,"
                    "math500:test/counting_and_probability/216.json",
                    help="predeclared quality-smoke problems (levels 1, 3, 5 of the pilot MATH set)")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--budget", type=float, default=0.05)
    ap.add_argument("--min-budget", type=int, default=128)
    ap.add_argument("--max-new-tokens", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--time-budget-s", type=float, default=2700)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from qspec.runio import (freeze_config, atomic_write_json, manifest_revision, file_fingerprint, read_jsonl_tolerant,
                             trace_hash)
    if a.samples <= 0 or a.k <= 0 or a.max_new_tokens <= 0 or not a.problem_ids.strip():
        raise SystemExit("invalid arguments: samples, k, max-new-tokens must be positive and problem ids non-empty")
    out = Path(a.out)
    rev = manifest_revision(a.model)
    parent = json.loads((Path(a.traces) / "config.json").read_text())
    pexp = parent.get("experiment", parent)
    if pexp.get("quant") != "bf16" or pexp.get("model") != a.model or pexp.get("model_revision") != rev:
        raise SystemExit(f"trace source is not a BF16 {a.model}@{rev} run")
    name, _, bits = a.draft.partition(":"); bits = bits or "bf16"
    qpath = FP / "models" / a.model.split("/")[-1] / bits / "dense_bf16" if name not in ("sparse", "target") else None
    freeze_config(out, dict(model=a.model, model_revision=rev, traces=str(Path(a.traces).resolve()),
                            traces_config_fingerprint=file_fingerprint(Path(a.traces) / "config.json"),
                            draft=name, bits=bits, quant_fingerprint=(file_fingerprint(qpath / "model.safetensors")
                                                                       if qpath else None),
                            k=a.k, budget=a.budget, min_budget=a.min_budget, max_new_tokens=a.max_new_tokens,
                            seed=a.seed, problem_ids=a.problem_ids, samples=a.samples,
                            eos="generation_config.eos_token_id", sampling=dict(temperature=0.6, top_p=0.95, top_k=20)))

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from qspec.data import load_benchmark
    from qspec_archive.drafts import Sampling, make_draft, speculative_generate, load_dense_quant
    from qspec.grade import grade_answer
    from qspec_archive.sparse_attn import SparseConfig

    toks, _ = read_jsonl_tolerant(Path(a.traces) / "tokens.jsonl")
    recs, _ = read_jsonl_tolerant(Path(a.traces) / "records.jsonl")
    committed = {(r["problem_id"], r["dataset"], r["sample_idx"]) for r in recs}
    want = a.problem_ids.split(",")
    traces = [t for t in toks if (t["problem_id"], t["dataset"], t["sample_idx"]) in committed and t["problem_id"] in want
              and t.get("quant") == "bf16"]
    assert len(traces) == len(want), f"missing predeclared problems: {set(want) - {t['problem_id'] for t in traces}}"
    gold = {}
    for ds in sorted({t["dataset"] for t in traces}):
        for p in load_benchmark(ds):
            gold[(ds, p.problem_id)] = p.gold_answer
    tok = AutoTokenizer.from_pretrained(a.model, revision=rev)
    from transformers import GenerationConfig
    eos = tuple(GenerationConfig.from_pretrained(a.model, revision=rev).eos_token_id)   # {151645, 151643}
    target = AutoModelForCausalLM.from_pretrained(a.model, revision=rev, dtype=torch.bfloat16).to("cuda").eval()
    qm = load_dense_quant(qpath, a.model) if qpath else None
    d = make_draft(name, target, qm) if name != "target" else None
    from qspec_archive.drafts import target_generate
    scfg = SparseConfig(budget_ratio=a.budget, num_min_budget=a.min_budget)
    t_start = time.time()
    for t in traces:
      for sidx in range(a.samples):
        path = out / "samples" / f"{t['problem_id'].replace('/', '_')}__s{sidx}__{name}_{bits}.json"
        th = trace_hash(t)
        if path.exists():
            old = json.loads(path.read_text())
            ok = (old.get("trace_hash") == th and old.get("arm") == name and old.get("bits") == bits
                  and old.get("sample") == sidx and old.get("eos") == list(eos) and old.get("terminal") in ("eos", "cap"))
            if not ok:
                raise SystemExit(f"existing observation {path.name} does not match this run; refusing")
            continue
        if a.time_budget_s and time.time() - t_start > a.time_budget_s:
            print("time budget reached; resubmit to continue", flush=True); return
        seed = zlib.crc32(f"{a.seed}|{t['problem_id']}|{sidx}|{a.draft}".encode())
        g = torch.Generator().manual_seed(seed)
        torch.cuda.synchronize(); t0 = time.time()
        if name == "target":
            res = target_generate(target, t["prompt_token_ids"], a.max_new_tokens, Sampling(), g, eos_ids=eos)
        else:
            res = speculative_generate(target, d, t["prompt_token_ids"], k=a.k, max_new_tokens=a.max_new_tokens,
                                       sampling=Sampling(), gen=g, eos_ids=eos, sparse_cfg=scfg if d.sparse else None)
        torch.cuda.synchronize(); dt = time.time() - t0
        text = tok.decode(res.tokens, skip_special_tokens=False)
        truncated = res.terminal_reason == "cap"
        gr = grade_answer(gold[(t["dataset"], t["problem_id"])], text, truncated=truncated)
        atomic_write_json(path, dict(problem_id=t["problem_id"], dataset=t["dataset"], sample=sidx, trace_hash=th,
                                     prompt_len=len(t["prompt_token_ids"]), eos=list(eos), model_revision=rev,
                                     code_commit=os.popen(f"git -C {FP / 'code'} rev-parse --short HEAD").read().strip(),
                                     arm=name, bits=bits, derived_seed=seed, total_tokens=len(res.tokens),
                                     truncated=truncated, terminal=res.terminal_reason, correct=bool(gr.correct),
                                     extracted_answer=gr.extracted_answer, has_think_end="</think>" in text,
                                     n_rounds=len(res.rounds),
                                     mean_R=(sum(r["n_appended"] for r in res.rounds) / len(res.rounds)) if res.rounds else None,
                                     seconds=dt, tokens=res.tokens))
        print(json.dumps(dict(problem_id=t["problem_id"], sample=sidx, arm=name, tokens=len(res.tokens),
                              correct=bool(gr.correct), truncated=truncated, seconds=round(dt, 1))), flush=True)
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
