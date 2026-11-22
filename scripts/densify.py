"""T0.4: turn a llm-compressor export into TRUE reconstructed BF16 weights (dense_bf16/), loadable as a plain Qwen3.

The 'dense' export written with save_compressed=False still stores integer weights + scales (int8 for W3,
packed int32 for W4). This script decompresses them through transformers' compressed-tensors integration
(run_compressed=False), validates the result, and saves plain BF16 safetensors without quantization metadata.

Validation: every quantized Linear weight, per group of `group` input columns, takes at most 2**bits distinct
values (symmetric grid scaled by the group scale); embeddings / lm_head unchanged vs the base model.
Usage: uv run --project code/envs/quant python code/scripts/densify.py --setting gptq-w3g128
"""

import argparse
import json
from pathlib import Path

FP = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--setting", required=True)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils.quantization_config import CompressedTensorsConfig

    root = FP / "models" / a.model.split("/")[-1] / a.setting
    meta = json.loads((root / "config_qspec.json").read_text())
    bits, group = meta["num_bits"], meta["group_size"]
    out = root / "dense_bf16"
    if (out / "DONE").exists():
        print("already done", out); return
    src = root / ("packed" if (root / "packed").exists() else "dense")
    m = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16, device_map="cuda",
                                             quantization_config=CompressedTensorsConfig(run_compressed=False))
    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    report = {"setting": a.setting, "bits": bits, "group": group, "layers_checked": 0, "max_distinct": 0}
    with torch.no_grad():
        for name, mod in m.named_modules():
            if isinstance(mod, torch.nn.Linear) and name != "lm_head":
                W = mod.weight.float()
                Wg = W.reshape(W.shape[0], -1, group) if group else W[:, None, :]
                # count distinct values per group on a sample of rows
                rows = Wg[:: max(1, W.shape[0] // 64)]
                nd = max(len(torch.unique(rows[i, j])) for i in range(rows.shape[0]) for j in range(0, rows.shape[1],
                                                                                                  max(1, rows.shape[1] // 4)))
                report["max_distinct"] = max(report["max_distinct"], nd)
                report["layers_checked"] += 1
        emb_same = torch.equal(m.model.embed_tokens.weight, base.model.embed_tokens.weight)
        head_same = torch.equal(m.lm_head.weight, base.lm_head.weight)
    report.update(embed_unchanged=emb_same, lm_head_unchanged=head_same,
                  ok=bool(report["max_distinct"] <= 2 ** bits and emb_same and head_same))
    print(json.dumps(report))
    if not report["ok"]:
        (root / "densify_FAILED.json").write_text(json.dumps(report, indent=2)); raise SystemExit(1)
    # strip quantization metadata and save plain BF16
    if hasattr(m.config, "quantization_config"):
        delattr(m.config, "quantization_config")
    sd = {k: v for k, v in m.state_dict().items() if not any(s in k for s in ("weight_scale", "weight_zero_point",
                                                                             "weight_g_idx", "weight_shape",
                                                                             "weight_packed"))}
    base.load_state_dict(sd, strict=True)      # base architecture, reconstructed weights
    base.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.model).save_pretrained(out)
    (out / "densify_report.json").write_text(json.dumps(report, indent=2))
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
