"""B3 offline overlap (diagnostic): beta_t along BF16 traces for each draft (PLAN.md B2/B3).

Writes OverlapRecords (one line per trace x draft). Re-entrant (skips existing keys).
Usage: uv run --project code/envs/hf python code/scripts/overlap_offline.py --traces results/A/pilot_vllm_bf16/tokens.jsonl \
          --drafts sparse,quant:gptq-w4g128,combined:gptq-w4g128 --k 8 --out results/B/overlap_pilot
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FP = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--models-dir", default=str(FP / "models"))
    ap.add_argument("--traces", required=True)
    ap.add_argument("--drafts", default="sparse,quant:gptq-w4g128,combined:gptq-w4g128")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--budget", type=float, default=0.05)
    ap.add_argument("--min-budget", type=int, default=128)
    ap.add_argument("--max-traces", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForCausalLM
    from qspec.drafts import Sampling
    from qspec.offline import OfflineCfg, overlap_along_trace
    from qspec.schemas import OverlapRecord, Provenance, write_jsonl

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rec_path = out / "overlap.jsonl"
    done = set()
    if rec_path.exists():
        for line in rec_path.read_text().splitlines():
            d = json.loads(line); done.add((d["problem_id"], d["draft"], d["bits"], d["k"]))
    target = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    qms = {}
    commit = os.popen(f"git -C {FP / 'code'} rev-parse --short HEAD").read().strip()
    traces = [json.loads(l) for l in Path(a.traces).read_text().splitlines() if l.strip()][: a.max_traces]
    for tr in traces:
        ids = tr["prompt_token_ids"] + tr["output_token_ids"]
        P = len(tr["prompt_token_ids"])
        for dspec in a.drafts.split(","):
            name, _, bits = dspec.partition(":"); bits = bits or "bf16"
            if (tr["problem_id"], name, bits, a.k) in done:
                continue
            if name == "sparse":
                dm = target
            else:
                if bits not in qms:
                    qms[bits] = AutoModelForCausalLM.from_pretrained(
                        Path(a.models_dir) / a.model.split("/")[-1] / bits / "dense", dtype=torch.bfloat16,
                        device_map="cuda").eval()
                dm = qms[bits]
            cfg = OfflineCfg(k=a.k, sparse=name != "quant", budget_ratio=a.budget, num_min_budget=a.min_budget)
            r = overlap_along_trace(target, dm, ids, P, cfg, Sampling())
            prov = Provenance(model_id=a.model, model_revision="see-manifest", quant_config=bits, engine="hf",
                              engine_version=transformers.__version__, code_commit=commit, seed=0,
                              sampling=dict(temperature=0.6, top_p=0.95, top_k=20),
                              draft_policy=dict(draft=name, k=a.k, budget=a.budget if cfg.sparse else 1.0,
                                                grid="fixed rounds of k, teacher-forced", cache="target history"))
            write_jsonl(rec_path, [OverlapRecord(prov, tr["problem_id"], name, a.k,
                                                 a.budget if cfg.sparse else 1.0, bits, P, **r)])
            b = r["beta"]
            print(json.dumps(dict(problem_id=tr["problem_id"], draft=name, bits=bits, n=len(b),
                                  mean_beta=sum(b) / max(1, len(b)))), flush=True)
            torch.cuda.empty_cache()
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
