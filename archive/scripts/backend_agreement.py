"""T0.4 backend-agreement gate (PLAN.md T0.4): HF (BF16, dense reconstructed weights) vs vLLM (BF16, packed).

For N development prompts, vLLM returns raw (pre-warper) top-T logprobs at every prompt position
(prompt_logprobs=T); HF computes full next-token distributions at the same positions. We report a
*truncated* total-variation distance over vLLM's top-T set plus the residual mass (labeled as such; it is not
full-distribution TV), and top-1 agreement. Run first for the unquantized pair (sets the tolerance), then for
the W4 pair. Post-warper agreement is reported on the same positions using the truncated support.

Usage: uv run --project code/envs/vllm python code/scripts/backend_agreement.py --pair bf16 --out results/T0.4/agree_bf16
       ... --pair gptq-w4g128 --out results/T0.4/agree_w4g128
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FP = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--pair", default="bf16")
    ap.add_argument("--n-prompts", type=int, default=20)
    ap.add_argument("--top", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    from qspec.data import load_benchmark, math_development_split, format_prompt
    from qspec.spec import warp_probs

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    dev, _ = math_development_split(load_benchmark("math500"))
    prompts = [tok(format_prompt(p, tok), add_special_tokens=False)["input_ids"] for p in dev[: a.n_prompts]]

    mdir = FP / "models" / a.model.split("/")[-1] / a.pair
    vllm_path = a.model if a.pair == "bf16" else str(mdir / "packed")
    hf_path = a.model if a.pair == "bf16" else str(mdir / "dense_bf16")

    llm = LLM(model=vllm_path, tokenizer=a.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.45,
              max_logprobs=a.top, seed=0, enforce_eager=True)
    sp = SamplingParams(max_tokens=1, prompt_logprobs=a.top, temperature=1.0)
    vouts = llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False)
    if a.pair == "bf16":
        hf = AutoModelForCausalLM.from_pretrained(hf_path, dtype=torch.bfloat16).to("cuda").eval()
    else:
        from qspec_archive.drafts import load_dense_quant
        hf = load_dense_quant(hf_path, a.model)

    tv_raw, tv_warp, top1 = [], [], []
    for p, vo in zip(prompts, vouts):
        with torch.no_grad():
            logits = hf(torch.tensor([p], device="cuda")).logits[0].float()      # [T, V]
        ph = logits.log_softmax(-1).exp().cpu()
        phw = warp_probs(logits, 0.6, 20, 0.95).cpu()
        for pos in range(1, len(p)):            # vLLM prompt_logprobs[pos] = dist of token pos given prefix < pos
            d = vo.prompt_logprobs[pos]
            if isinstance(d, list):          # some vLLM versions wrap one position's dict(s) in a list
                merged = {}
                for e in d:
                    if isinstance(e, dict):
                        merged.update(e)
                d = merged or None
            if not d:
                continue
            ids = torch.tensor(list(d.keys()))
            pv = torch.tensor([d[i].logprob for i in d]).exp()
            h = ph[pos - 1, ids]
            tv_raw.append(0.5 * ((pv - h).abs().sum() + abs((1 - pv.sum()) - (1 - h.sum()))).item())
            # post-warper on the truncated support (top-k 20 lies inside the top-T set)
            pvw = warp_probs(torch.full((ph.shape[1],), float("-inf")).index_put((ids,), pv.log()), 0.6, 20, 0.95)
            tv_warp.append(0.5 * (pvw - phw[pos - 1]).abs().sum().item())
            top1.append(int(ids[pv.argmax()].item() == ph[pos - 1].argmax().item()))

    def summ(x):
        x = np.array(x)
        return dict(n=len(x), mean=float(x.mean()), p99=float(np.quantile(x, 0.99)), max=float(x.max()))

    res = dict(pair=a.pair, metric="truncated TV over vLLM top-%d + residual mass (not full-distribution TV)" % a.top,
               raw=summ(tv_raw), warped=summ(tv_warp), top1_agreement=float(np.mean(top1)),
               vllm_path=vllm_path, hf_path=hf_path, n_positions=len(tv_raw),
               prompt_ids=[p.problem_id for p in dev[: a.n_prompts]],
               model_revision=json.load(open(FP / "hf_cache" / "qspec_manifest.json")).get("models", {}).get(a.model, "see manifest")
               if (FP / "hf_cache" / "qspec_manifest.json").exists() else "unknown",
               sampling=dict(temperature=0.6, top_k=20, top_p=0.95),
               versions=dict(vllm=__import__("vllm").__version__, transformers=__import__("transformers").__version__),
               rule="W4 passes iff mean<=max(2*mean_U,0.01), p99<=max(2*p99_U,0.05) (raw & warped), top1>=top1_U-0.02; agreed 2026-11-22 before inspection")
    (out / "agreement.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
