"""B3 online acceptance (PLAN.md B3): real speculative rounds from BF16-trace prefixes.

For each trace in --traces (tokens.jsonl from A2 BF16 runs) and each prefix length in --prefixes (tokens of
generated output kept; the prompt is always included), continue generation speculatively for --rounds rounds
with every requested draft. Exactness holds for continuations, so each (prefix, draft) segment yields
unbiased round statistics at that context length. Writes RoundRecords (+ a segment summary) per draft.

Re-entrant: segments already present in rounds.jsonl are skipped.

Usage:
  uv run --project code/envs/hf python code/scripts/accept_online.py --traces results/A/<bf16 run>/tokens.jsonl \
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--models-dir", default=str(FP / "models"))
    ap.add_argument("--traces", required=True)
    ap.add_argument("--drafts", default="sparse,quant:gptq-w4g128,combined:gptq-w4g128")
    ap.add_argument("--prefixes", default="0,2048,8192")
    ap.add_argument("--rounds", type=int, default=48)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--budget", type=float, default=0.05)
    ap.add_argument("--min-budget", type=int, default=128)
    ap.add_argument("--max-traces", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from qspec.drafts import Sampling, make_draft, speculative_generate
    from qspec.sparse_attn import SparseConfig
    from qspec.schemas import Provenance, RoundRecord, write_jsonl
    import transformers

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rec_path, seg_path = out / "rounds.jsonl", out / "segments.jsonl"
    done = set()
    if seg_path.exists():
        for line in seg_path.read_text().splitlines():
            d = json.loads(line); done.add((d["problem_id"], d["sample_idx"], d["prefix"], d["draft"], d["bits"]))

    tok = AutoTokenizer.from_pretrained(a.model)
    eos = tuple({tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} - {None})
    target = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    quant_models = {}

    def qmodel(bits):
        if bits not in quant_models:
            path = Path(a.models_dir) / a.model.split("/")[-1] / bits / "dense"
            quant_models[bits] = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                                                      device_map="cuda").eval()
        return quant_models[bits]

    sampling = Sampling()
    cfg = SparseConfig(budget_ratio=a.budget, num_min_budget=a.min_budget)
    commit = os.popen(f"git -C {FP / 'code'} rev-parse --short HEAD").read().strip()
    traces = [json.loads(l) for l in Path(a.traces).read_text().splitlines() if l.strip()][: a.max_traces]

    for tr in traces:
        pid, sidx = tr["problem_id"], tr.get("sample_idx", 0)
        prompt, outp = tr["prompt_token_ids"], tr["output_token_ids"]
        for P in [int(x) for x in a.prefixes.split(",")]:
            if P > len(outp) - 1:
                continue          # trace too short for this prefix: cell reported missing
            for dspec in a.drafts.split(","):
                name, _, bits = dspec.partition(":")
                bits = bits or "bf16"
                key = (pid, sidx, P, name, bits)
                if key in done:
                    continue
                d = make_draft(name, target, qmodel(bits) if name != "sparse" else None)
                g = torch.Generator().manual_seed(zlib.crc32(f"{a.seed}|{pid}|{sidx}|{P}|{name}|{bits}".encode()))
                ids = prompt + outp[:P]
                torch.cuda.synchronize(); t0 = time.time()
                res = speculative_generate(target, d, ids, k=a.k, max_new_tokens=a.rounds * (a.k + 1),
                                           sampling=sampling, gen=g, eos_ids=eos,
                                           sparse_cfg=cfg if d.sparse else None, max_rounds=a.rounds)
                torch.cuda.synchronize(); dt = time.time() - t0
                prov = Provenance(model_id=a.model, model_revision="see-manifest", quant_config=bits, engine="hf",
                                  engine_version=transformers.__version__, code_commit=commit, seed=a.seed,
                                  sampling=dict(temperature=0.6, top_p=0.95, top_k=20),
                                  draft_policy=dict(draft=name, k=a.k, budget=a.budget if d.sparse else 1.0,
                                                    min_budget=a.min_budget, cache="target-history+draft-in-round",
                                                    selection="pillar-mean-prob-last-verify, dense cold start"))
                recs = [RoundRecord(prov, pid, name, a.k, a.budget if d.sparse else 1.0, bits, **r)
                        for r in res.rounds]
                write_jsonl(rec_path, recs)
                n_app = sum(r["n_appended"] for r in res.rounds)
                seg = dict(problem_id=pid, sample_idx=sidx, prefix=P, context_start=len(ids), draft=name, bits=bits,
                           k=a.k, rounds=len(res.rounds), appended=n_app,
                           mean_R=n_app / max(1, len(res.rounds)), terminal=res.terminal_reason, seconds=dt)
                with open(seg_path, "a") as fh:
                    fh.write(json.dumps(seg) + "\n")
                print(json.dumps(seg), flush=True)
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
