"""C1 analytic cost model (PLAN.md C1). Outputs are *analytic scenarios*, never measured costs.

Per decoding step of a batch of b sequences at context length L:
  bytes  = weight bytes (read once, shared by the batch) + b * KV bytes read
  flops  = b * q_tokens * (2 * linear params + attention flops)
  time   = max(bytes / HBM bandwidth, flops / peak)        (roofline)
A draft step reads quantized weights and/or a sparse subset of the KV cache; a verification pass is a
target step with k+1 query tokens per sequence (same bytes, (k+1)x the flops).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class ModelShape:
    name: str
    hidden: int
    intermediate: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    tied_embeddings: bool

    @classmethod
    def from_hf_config(cls, name: str, cfg: dict) -> "ModelShape":
        return cls(name, cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"],
                   cfg["num_attention_heads"], cfg["num_key_value_heads"],
                   cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"]),
                   cfg["vocab_size"], bool(cfg.get("tie_word_embeddings", False)))

    # --- parameter counts ---
    def linear_params_per_layer(self) -> list:
        """(in, out) of each quantizable linear layer in one decoder block."""
        h, hd = self.hidden, self.head_dim
        return [(h, self.heads * hd), (h, self.kv_heads * hd), (h, self.kv_heads * hd),
                (self.heads * hd, h), (h, self.intermediate), (h, self.intermediate), (self.intermediate, h)]

    def linear_params(self) -> int:
        return self.layers * sum(i * o for i, o in self.linear_params_per_layer())

    def lm_head_params(self) -> int:
        return self.vocab * self.hidden

    def kv_bytes_per_token(self, dtype_bytes: int = 2) -> int:
        return 2 * self.layers * self.kv_heads * self.head_dim * dtype_bytes


# Built-in shapes (Qwen3 model cards / config.json); prefer from_hf_config when the config is cached.
QWEN3_1P7B = ModelShape("Qwen/Qwen3-1.7B", 2048, 6144, 28, 16, 8, 128, 151936, True)
QWEN3_8B = ModelShape("Qwen/Qwen3-8B", 4096, 12288, 36, 32, 8, 128, 151936, False)


@dataclass(frozen=True)
class QuantSetting:
    name: str
    bits: int            # 16 = unquantized BF16
    group: int           # group size along the input dim; -1 = per output channel
    scale_bytes: int = 2  # fp16 scale per group
    zero_bits: int = 0    # symmetric GPTQ: no stored zero point needed (packed formats may still store one)

    def bytes_per_linear(self, n_in: int, n_out: int) -> float:
        if self.bits >= 16:
            return 2.0 * n_in * n_out
        groups_per_col = 1 if self.group == -1 else math.ceil(n_in / self.group)
        meta = n_out * groups_per_col * (self.scale_bytes + self.zero_bits / 8)
        return n_in * n_out * self.bits / 8 + meta


BF16 = QuantSetting("bf16", 16, -1)
W4G128 = QuantSetting("gptq-w4g128", 4, 128)
W3G128 = QuantSetting("gptq-w3g128", 3, 128)
W4PC = QuantSetting("gptq-w4pc", 4, -1)
W2G64 = QuantSetting("gptq-w2g64", 2, 64)


@dataclass(frozen=True)
class GPU:
    name: str = "A100-SXM4-40GB"
    hbm_bw: float = 1.555e12     # bytes/s
    peak_flops: float = 312e12   # dense BF16 tensor-core FLOP/s
    mem_bytes: float = 40e9


A100_40GB = GPU()


def weight_bytes(m: ModelShape, q: QuantSetting) -> float:
    """Bytes of weights read per step: quantized linears + BF16 LM head (embedding row lookup ignored).
    Embeddings and LM head stay BF16 (PLAN.md 1.3); for tied models the LM head is the embedding matrix."""
    lin = m.layers * sum(q.bytes_per_linear(i, o) for i, o in m.linear_params_per_layer())
    return lin + 2.0 * m.lm_head_params()


def weight_storage_bytes(m: ModelShape, q: QuantSetting) -> float:
    extra_embed = 0.0 if m.tied_embeddings else 2.0 * m.vocab * m.hidden
    return weight_bytes(m, q) + extra_embed


def kv_tokens_read(L: int, budget: float, min_tokens: int = 128, k_round: int = 0) -> float:
    """Tokens of KV read per sequence per step. budget = 1 -> dense; else PillarAttn max(min, rho*L)
    plus the tokens of the current round."""
    if budget >= 1.0:
        return float(L)
    return min(float(L), max(min_tokens, budget * L)) + k_round


@dataclass
class StepCost:
    bytes: float
    flops: float
    time_s: float
    bound: str


def step_cost(m: ModelShape, q: QuantSetting, b: int, L: int, budget: float = 1.0, q_tokens: int = 1,
              gpu: GPU = A100_40GB, k_round: int = 0) -> StepCost:
    kv_tok = kv_tokens_read(L, budget, k_round=k_round)
    by = weight_bytes(m, q) + b * kv_tok * m.kv_bytes_per_token()
    attn_flops = 4 * m.layers * m.heads * m.head_dim * kv_tok   # QK^T and PV per query token
    fl = b * q_tokens * (2 * (m.linear_params() + m.lm_head_params()) + attn_flops)
    t_mem, t_cmp = by / gpu.hbm_bw, fl / gpu.peak_flops
    return StepCost(by, fl, max(t_mem, t_cmp), "memory" if t_mem >= t_cmp else "compute")


def memory_feasible(m: ModelShape, b: int, L: int, quant_copies=(BF16, W4G128), gpu: GPU = A100_40GB,
                    workspace_gb: float = 4.0) -> bool:
    need = sum(weight_storage_bytes(m, q) for q in quant_copies) + b * L * m.kv_bytes_per_token() \
        + workspace_gb * 1e9
    return need <= gpu.mem_bytes


DRAFTS = {
    # name: (weight setting, budget)
    "quant": lambda bits, rho: (bits, 1.0),
    "sparse": lambda bits, rho: (BF16, rho),
    "combined": lambda bits, rho: (bits, rho),
}


def relative_costs(m: ModelShape, draft: str, b: int, L: int, k: int, bits: QuantSetting = W4G128,
                   rho: float = 0.05, gpu: GPU = A100_40GB) -> dict:
    """c (draft step / target step) and v (verification of k+1 tokens / target step), analytic."""
    target = step_cost(m, BF16, b, L, gpu=gpu).time_s
    wq, budget = DRAFTS[draft](bits, rho)
    c = step_cost(m, wq, b, L, budget=budget, gpu=gpu, k_round=k).time_s / target
    v = step_cost(m, BF16, b, L, q_tokens=k + 1, gpu=gpu).time_s / target
    return {"c": c, "v": v}


def speedup(expected_R: float, k: int, c: float, v: float, o: float = 0.0) -> float:
    """S = E[R] / (v + k c + o) (PLAN.md Section 0)."""
    return expected_R / (v + k * c + o)


def iid_expected_R(alpha: float, k: int) -> float:
    """Reference curve only (assumes i.i.d. acceptance): (1 - alpha^{k+1}) / (1 - alpha)."""
    if alpha >= 1.0:
        return k + 1.0
    return (1 - alpha ** (k + 1)) / (1 - alpha)


def load_shape(name: str, hf_home: Optional[str] = None) -> ModelShape:
    """Shape from a cached config.json if available, else the built-in constant."""
    import glob, os
    hf_home = hf_home or os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    pat = os.path.join(hf_home, "hub", "models--" + name.replace("/", "--"), "snapshots", "*", "config.json")
    hits = sorted(glob.glob(pat))
    if hits:
        return ModelShape.from_hf_config(name, json.loads(Path(hits[-1]).read_text()))
    return {"Qwen/Qwen3-1.7B": QWEN3_1P7B, "Qwen/Qwen3-8B": QWEN3_8B}[name]
