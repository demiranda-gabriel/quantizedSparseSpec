"""B3 sampled-quality gate (Codex B3 review): FULL speculative generations with the same prompt, cap and EOS as the
target-only runs, no max_rounds, graded with the shared grader. Compare accuracy / length with the HF BF16 target-only
control (same backend, A2 HF control) — never with fixed-round segment lengths.

Prompts come from the committed A2 BF16 pilot (identical native prompt token ids); gold answers from qspec.data.
One atomic file per (problem, draft) in <out>/samples/; frozen run config; re-entrant.
Usage: uv run --project code/envs/hf python code/scripts/spec_generate.py --draft combined:gptq-w4g128 \
          --family math --out results/B/quality_combined_w4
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
    ap.add_argument("--draft", required=True, help="sparse | quant:<bits> | combined:<bits>")
    ap.add_argument("--family", default="math", choices=["math", "aime", "all"])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--budget", type=float, default=0.05)
    ap.add_argument("--min-budget", type=int, default=128)
    ap.add_argument("--max-new-tokens", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--time-budget-s", type=float, default=2700)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from qspec.runio import (freeze_config, atomic_write_json, manifest_revision, file_fingerprint, read_jsonl_tolerant)
    out = Path(a.out)
    rev = manifest_revision(a.model)
    name, _, bits = a.draft.partition(":"); bits = bits or "bf16"
    qpath = FP / "models" / a.model.split("/")[-1] / bits / "dense_bf16" if name != "sparse" else None
    freeze_config(out, dict(model=a.model, model_revision=rev, traces=str(Path(a.traces).resolve()),
                            traces_config_fingerprint=file_fingerprint(Path(a.traces) / "config.json"),
                            draft=name, bits=bits, quant_fingerprint=(file_fingerprint(qpath / "model.safetensors")
                                                                       if qpath else None),
                            k=a.k, budget=a.budget, min_budget=a.min_budget, max_new_tokens=a.max_new_tokens,
                            seed=a.seed, family=a.family, sampling=dict(temperature=0.6, top_p=0.95, top_k=20)))

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from qspec.data import load_benchmark
    from qspec.drafts import Sampling, make_draft, speculative_generate, load_dense_quant
    from qspec.grade import grade_answer
    from qspec.sparse_attn import SparseConfig

    toks, _ = read_jsonl_tolerant(Path(a.traces) / "tokens.jsonl")
    recs, _ = read_jsonl_tolerant(Path(a.traces) / "records.jsonl")
    committed = {(r["problem_id"], r["dataset"], r["sample_idx"]) for r in recs}
    traces = [t for t in toks if (t["problem_id"], t["dataset"], t["sample_idx"]) in committed
              and (a.family == "all" or t["dataset"].startswith(a.family))]
    gold = {}
    for ds in sorted({t["dataset"] for t in traces}):
        for p in load_benchmark(ds):
            gold[(ds, p.problem_id)] = p.gold_answer
    tok = AutoTokenizer.from_pretrained(a.model, revision=rev)
    eos = tuple({tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} - {None})
    target = AutoModelForCausalLM.from_pretrained(a.model, revision=rev, dtype=torch.bfloat16).to("cuda").eval()
    qm = load_dense_quant(qpath, a.model) if qpath else None
    d = make_draft(name, target, qm)
    scfg = SparseConfig(budget_ratio=a.budget, num_min_budget=a.min_budget)
    t_start = time.time()
    for t in traces:
        path = out / "samples" / f"{t['dataset']}__{t['problem_id'].replace('/', '_')}__{t['sample_idx']}.json"
        if path.exists():
            continue
        if a.time_budget_s and time.time() - t_start > a.time_budget_s:
            print("time budget reached; resubmit to continue", flush=True); return
        seed = zlib.crc32(f"{a.seed}|{t['problem_id']}|{t['sample_idx']}|{a.draft}".encode())
        g = torch.Generator().manual_seed(seed)
        torch.cuda.synchronize(); t0 = time.time()
        res = speculative_generate(target, d, t["prompt_token_ids"], k=a.k, max_new_tokens=a.max_new_tokens,
                                   sampling=Sampling(), gen=g, eos_ids=eos, sparse_cfg=scfg if d.sparse else None)
        torch.cuda.synchronize(); dt = time.time() - t0
        text = tok.decode(res.tokens, skip_special_tokens=False)
        truncated = res.terminal_reason == "cap"
        gr = grade_answer(gold[(t["dataset"], t["problem_id"])], text, truncated=truncated)
        think_end = text.find("</think>")
        atomic_write_json(path, dict(problem_id=t["problem_id"], dataset=t["dataset"], sample_idx=t["sample_idx"],
                                     draft=name, bits=bits, derived_seed=seed, total_tokens=len(res.tokens),
                                     truncated=truncated, terminal=res.terminal_reason, correct=bool(gr.correct),
                                     extracted_answer=gr.extracted_answer, has_think_end=think_end >= 0,
                                     n_rounds=len(res.rounds),
                                     mean_R=sum(r["n_appended"] for r in res.rounds) / max(1, len(res.rounds)),
                                     seconds=dt, tokens=res.tokens))
        print(json.dumps(dict(problem_id=t["problem_id"], tokens=len(res.tokens), correct=bool(gr.correct),
                              truncated=truncated, seconds=round(dt, 1))), flush=True)
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
