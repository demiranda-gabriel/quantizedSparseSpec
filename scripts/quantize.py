"""T0.4: GPTQ checkpoints for the quantization-setting axis (PLAN.md 1.3).

One setting per invocation (re-entrant: skips if the output already has DONE). Writes
  <out>/<setting>/dense/   reconstructed (fake-quantized) BF16 weights, loadable by HF Qwen3 class
  <out>/<setting>/packed/  compressed-tensors checkpoint for vLLM (only for settings vLLM runs in BF16: W4 g128)
  <out>/<setting>/config_qspec.json  quantizer, calibration, provenance

Usage (GPU job):
  uv run --project code/envs/quant python code/scripts/quantize.py --setting gptq-w4g128 --out final_project/models
Quantizer: GPTQ, symmetric, same 256 calibration samples for every setting; embeddings and lm_head in BF16.
"""

import argparse
import json
import os
import time
from pathlib import Path

SETTINGS = {
    "gptq-w4g128": dict(num_bits=4, group_size=128, strategy="group", packed=True),
    "gptq-w3g128": dict(num_bits=3, group_size=128, strategy="group", packed=False),
    "gptq-w4pc": dict(num_bits=4, group_size=None, strategy="channel", packed=False),
    "gptq-w2g64": dict(num_bits=2, group_size=64, strategy="group", packed=False),
}
CALIB_DS = ("HuggingFaceH4/ultrachat_200k", "train_sft")
N_CALIB, SEQ_LEN, CALIB_SEED = 256, 2048, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme

    cfg = SETTINGS[a.setting]
    root = Path(a.out) / a.model.split("/")[-1] / a.setting
    if (root / "DONE").exists():
        print("already done:", root); return
    root.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda")

    ds = load_dataset(*CALIB_DS[:1], split=f"{CALIB_DS[1]}").shuffle(seed=CALIB_SEED).select(range(N_CALIB))
    ds = ds.map(lambda ex: {"text": tok.apply_chat_template(ex["messages"], tokenize=False)})
    ds = ds.map(lambda ex: tok(ex["text"], max_length=SEQ_LEN, truncation=True, add_special_tokens=False),
                remove_columns=ds.column_names)

    wargs = QuantizationArgs(num_bits=cfg["num_bits"], type="int", symmetric=True, strategy=cfg["strategy"],
                             group_size=cfg["group_size"], dynamic=False, observer="minmax")
    scheme = QuantizationScheme(targets=["Linear"], weights=wargs)
    recipe = GPTQModifier(config_groups={"group_0": scheme}, ignore=["lm_head"], dampening_frac=0.01)

    t0 = time.time()
    oneshot(model=model, dataset=ds, recipe=recipe, max_seq_length=SEQ_LEN, num_calibration_samples=N_CALIB)
    t_q = time.time() - t0

    if cfg["packed"]:
        model.save_pretrained(root / "packed", save_compressed=True)
        tok.save_pretrained(root / "packed")
    model.save_pretrained(root / "dense", save_compressed=False)
    tok.save_pretrained(root / "dense")

    from huggingface_hub import HfApi
    try:
        rev = HfApi().model_info(a.model).sha
    except Exception:
        rev = "unknown"
    meta = dict(model=a.model, model_revision=rev, setting=a.setting, quantizer="GPTQ (llm-compressor)",
                symmetric=True, **{k: v for k, v in cfg.items()}, ignore=["lm_head", "embed_tokens (not Linear)"],
                calib_dataset=list(CALIB_DS), n_calib=N_CALIB, seq_len=SEQ_LEN, calib_seed=CALIB_SEED,
                dampening_frac=0.01, quantize_seconds=t_q, gpu=torch.cuda.get_device_name())
    (root / "config_qspec.json").write_text(json.dumps(meta, indent=2))
    (root / "DONE").write_text("ok\n")
    print("done", root, f"{t_q:.0f}s")


if __name__ == "__main__":
    main()
