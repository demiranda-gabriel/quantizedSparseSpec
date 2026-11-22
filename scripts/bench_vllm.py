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
from qspec.costmodel import QWEN3_1P7B, QWEN3_8B, memory_feasible  # noqa: E402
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

    max_len = max(int(x) for x in a.contexts.split(",")) + a.decode_n + a.k + 16
    llm = LLM(model=a.model_path or a.model, tokenizer=a.model, dtype="bfloat16", max_model_len=max_len,
              gpu_memory_utilization=0.88, enable_prefix_caching=True, seed=0)
    gpu = torch.cuda.get_device_name()
    prov = Provenance(model_id=a.model, model_revision="see-hf_cache", quant_config=a.quant, engine="vllm",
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
        cached = min((o.num_cached_tokens or 0) for o in outs)
        return time.perf_counter() - t, cached
    raw_path = out / "raw_samples.jsonl"

    for L in [int(x) for x in a.contexts.split(",")]:
        for b in [int(x) for x in a.batches.split(",")]:
            if not memory_feasible(shape, b, L + a.decode_n):
                print(f"skip infeasible b={b} L={L}"); continue
            if (b, L, "target") in done and (b, L, "verify_prefill_api") in done:
                continue
            try:
                # decode step: difference of two generations on the same (prefix-cached) prompts (C2 review fixes:
                # >= --repeats pairs, warm-up of both paths, cache hits checked, raw samples saved)
                ps = prompts(b, L, 0)
                timed(ps, 1); timed(ps, 1 + a.decode_n)          # warm-up: prefill path + long decode path
                d, hits = [], []
                for _ in range(a.repeats):
                    (t1, c1), (tN, cN) = timed(ps, 1), timed(ps, 1 + a.decode_n)
                    d.append((tN - t1) / a.decode_n * 1e3); hits.append(min(c1, cN))
                block_aligned = (L // 16) * 16
                if min(hits) < block_aligned - 16:
                    print(f"WARNING b={b} L={L}: prefix cache hits {min(hits)} < {block_aligned}", flush=True)
                ds = sorted(d)
                recs = [TimingRecord(prov, "vllm", a.model, a.quant, "dense", b, L, a.k, "target",
                                     statistics.median(ds), ds[len(ds) // 10], ds[-1 - len(ds) // 10], len(ds), gpu,
                                     torch.cuda.max_memory_allocated() / 1e9)]
                # prefill-API timing of k+1 new tokens over a cached prefix (labeled 'verify_prefill_api': includes
                # scheduling + a non-graph prefill path + one sample; NOT the speculative verification cost)
                v, vh = [], []
                base = prompts(b, L, 0)
                for r in range(a.repeats + 2):
                    g = torch.Generator().manual_seed(r)
                    ext = [{"prompt_token_ids": p["prompt_token_ids"] + torch.randint(100, vocab, (a.k + 1,),
                            generator=g).tolist()} for p in base]
                    tv, cv = timed(ext, 1)
                    if r >= 2:                                     # first two are warm-up
                        v.append(tv * 1e3); vh.append(cv)
                vs = sorted(v)
                recs.append(TimingRecord(prov, "vllm", a.model, a.quant, "dense", b, L, a.k, "verify_prefill_api",
                                         statistics.median(vs), vs[len(vs) // 10], vs[-1 - len(vs) // 10], len(vs), gpu,
                                         torch.cuda.max_memory_allocated() / 1e9))
                with open(raw_path, "a") as fh:
                    fh.write(json.dumps(dict(b=b, L=L, decode_ms=d, decode_cache_hits=hits, verify_ms=v,
                                             verify_cache_hits=vh)) + "\n")
                write_jsonl(rec_path, recs)
                print(f"b={b} L={L} decode={recs[0].latency_ms:.2f}ms verify={recs[1].latency_ms:.2f}ms", flush=True)
            except Exception as e:  # OOM etc.: record and continue
                print(f"FAILED b={b} L={L}: {e!r}", flush=True)
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
