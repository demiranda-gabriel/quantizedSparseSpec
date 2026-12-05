"""C2: measured per-step costs in vLLM (PLAN.md C2). One model/quant per invocation; writes TimingRecords.

For each feasible (batch b, context L):
  target/decode step  = (latency(out=1+N) - latency(out=1)) / N   with random prompts of length L, ignore_eos
  verify(k+1)         = latency of a prompt of length L+k+1 whose first L tokens are prefix-cached, max_tokens=1,
                        minus nothing (includes one sampling step; labeled 'verify_prefill')
Medians over --repeats after warm-up; CUDA graphs as vLLM uses them by default.

Usage: uv run --project code/envs/vllm python code/scripts/bench_vllm.py --model Qwen/Qwen3-1.7B --quant bf16 --out results/C/vllm_bf16
       (--quant gptq-w4g128 --model-path final_project/models/Qwen3-1.7B/gptq-w4g128/packed)
"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qspec_archive.costmodel import QWEN3_1P7B, QWEN3_8B, memory_feasible  # noqa: E402
from qspec.schemas import Provenance, TimingRecord, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--model-path", default=None, help="local checkpoint (quantized); default = --model")
    ap.add_argument("--quant", default="bf16")
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument("--contexts", default="1024,4096,16384,32768")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--decode-n", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    shape = QWEN3_1P7B if "1.7B" in a.model else QWEN3_8B
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rec_path = out / "timing.jsonl"
    done = set()
    if rec_path.exists():
        for line in rec_path.read_text().splitlines():
            d = json.loads(line); done.add((d["batch"], d["context_len"], d["step"]))

    from qspec.runio import freeze_config, manifest_revision, file_fingerprint
    ck = Path(a.model_path) if a.model_path else None
    freeze_config(out, dict(model=a.model, model_revision=manifest_revision(a.model), quant=a.quant,
                            model_path=str(ck) if ck else None,
                            checkpoint_fingerprint=(file_fingerprint(next(ck.glob("*.safetensors"))) if ck else None),
                            batches=a.batches, contexts=a.contexts, k=a.k, decode_n=a.decode_n, repeats=a.repeats))
    max_len = max(int(x) for x in a.contexts.split(",")) + a.decode_n + a.k + 16
    llm = LLM(model=a.model_path or a.model, tokenizer=a.model, revision=None if a.model_path else manifest_revision(a.model), dtype="bfloat16", max_model_len=max_len,
              gpu_memory_utilization=0.88, enable_prefix_caching=True, seed=0)
    gpu = torch.cuda.get_device_name()
    bs = int(llm.llm_engine.vllm_config.cache_config.block_size)
    bsp = out / "block_size.json"          # recorded separately so the frozen run_config stays comparable on resume
    if bsp.exists() and json.loads(bsp.read_text())["block_size"] != bs:
        raise SystemExit(f"block size changed on resume: {json.loads(bsp.read_text())} -> {bs}")
    bsp.write_text(json.dumps({"block_size": bs}))
    prov = Provenance(model_id=a.model, model_revision=manifest_revision(a.model), quant_config=a.quant, engine="vllm",
                      engine_version=vllm.__version__, code_commit=os.popen(
                          f"git -C {Path(__file__).resolve().parents[1]} rev-parse --short HEAD").read().strip(),
                      seed=0, sampling={"temperature": 0.0})
    vocab = shape.vocab - 1000

    def prompts(b, L, salt):
        g = torch.Generator().manual_seed(1000 * L + b + salt)
        return [{"prompt_token_ids": torch.randint(100, vocab, (L,), generator=g).tolist()} for _ in range(b)]

    def timed(ps, n_out):
        """Returns (seconds, min cached prompt tokens over the batch)."""
        sp = SamplingParams(temperature=0.0, max_tokens=n_out, ignore_eos=True)
        torch.cuda.synchronize(); t = time.perf_counter()
        outs = llm.generate(ps, sp, use_tqdm=False)
        torch.cuda.synchronize()
        return time.perf_counter() - t, [int(o.num_cached_tokens or 0) for o in outs]
    raw_path = out / "raw_samples.jsonl"

    for L in [int(x) for x in a.contexts.split(",")]:
        for b in [int(x) for x in a.batches.split(",")]:
            if not memory_feasible(shape, b, L + a.decode_n):
                print(f"skip infeasible b={b} L={L}"); continue
            if (b, L, "target") in done and (b, L, "verify_prefill_api") in done:
                continue
            try:
                # decode step = (t(1+N) - t(1)) / N on the same prefix-cached prompts. Valid pair: every request of
                # both calls hit exactly floor((L-1)/bs)*bs cached tokens. Sample until >= --repeats valid pairs (PLAN:
                # >= 20 after warm-up) or the attempt budget runs out -> insufficient_valid_samples (C2 review).
                torch.cuda.reset_peak_memory_stats()
                need_dec = ((L - 1) // bs) * bs
                ps = prompts(b, L, 0)
                timed(ps, 1); timed(ps, 1 + a.decode_n)
                pairs, attempts = [], 0
                while sum(p_["valid"] for p_ in pairs) < a.repeats and attempts < 2 * a.repeats:
                    attempts += 1
                    (t1, h1), (tN, hN) = timed(ps, 1), timed(ps, 1 + a.decode_n)
                    pairs.append(dict(t1_ms=t1 * 1e3, tN_ms=tN * 1e3, hits_1=h1, hits_N=hN,
                                      valid=all(h == need_dec for h in h1 + hN),
                                      decode_ms=(tN - t1) / a.decode_n * 1e3))
                d = sorted(p_["decode_ms"] for p_ in pairs if p_["valid"])
                status = {"target": "ok" if len(d) >= a.repeats else "insufficient_valid_samples"}
                recs = []
                if status["target"] == "ok":
                    recs.append(TimingRecord(prov, "vllm", a.model, a.quant, "dense", b, L, a.k, "target",
                                             statistics.median(d), d[len(d) // 10], d[-1 - len(d) // 10], len(d), gpu,
                                             torch.cuda.max_memory_allocated() / 1e9))
                # prefill-API timing of exactly k+1 new tokens over a cached prefix of exactly L tokens (L must be a
                # multiple of the block size; each request must report hits == L). Labeled verify_prefill_api: it
                # includes scheduling and one sample, and is NOT the speculative verification cost.
                vsamples, attempts = [], 0
                base = prompts(b, L, 0)
                if L % bs:
                    status["verify_prefill_api"] = f"skipped: L not a multiple of block size {bs}"
                else:
                    r = 0
                    while sum(x["valid"] for x in vsamples) < a.repeats and attempts < 2 * a.repeats + 2:
                        attempts += 1
                        g = torch.Generator().manual_seed(r); r += 1
                        ext = [{"prompt_token_ids": p["prompt_token_ids"] + torch.randint(100, vocab, (a.k + 1,),
                                generator=g).tolist()} for p in base]
                        tv, hv = timed(ext, 1)
                        if attempts > 2:                               # first two are warm-up
                            vsamples.append(dict(ms=tv * 1e3, hits=hv, new_prefill=[L + a.k + 1 - h for h in hv],
                                                 valid=all(h == L for h in hv)))
                    v = sorted(x["ms"] for x in vsamples if x["valid"])
                    status["verify_prefill_api"] = "ok" if len(v) >= a.repeats else "insufficient_valid_samples"
                    if status["verify_prefill_api"] == "ok":
                        recs.append(TimingRecord(prov, "vllm", a.model, a.quant, "dense", b, L, a.k,
                                                 "verify_prefill_api", statistics.median(v), v[len(v) // 10],
                                                 v[-1 - len(v) // 10], len(v), gpu,
                                                 torch.cuda.max_memory_allocated() / 1e9))
                with open(raw_path, "a") as fh:
                    fh.write(json.dumps(dict(b=b, L=L, block_size=bs, status=status, pairs=pairs, verify=vsamples)) + "\n")
                if recs:
                    write_jsonl(rec_path, recs)
                print(f"b={b} L={L} status={status} " + " ".join(f"{r_.step}={r_.latency_ms:.2f}ms" for r_ in recs),
                      flush=True)
            except Exception as e:  # OOM etc.: record and continue
                print(f"FAILED b={b} L={L}: {e!r}", flush=True)
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
