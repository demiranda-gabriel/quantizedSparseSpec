import pytest

from qspec_archive.costmodel import (QWEN3_1P7B, QWEN3_8B, BF16, W4G128, W3G128, W4PC, weight_bytes, memory_feasible,
                             relative_costs, speedup, iid_expected_R, step_cost, load_shape)


def test_kv_bytes_per_token():
    assert QWEN3_1P7B.kv_bytes_per_token() == 28 * 8 * 128 * 2 * 2 == 114688      # ~0.11 MB
    assert QWEN3_8B.kv_bytes_per_token() == 36 * 8 * 128 * 2 * 2 == 147456        # ~0.15 MB


def test_param_counts_plausible():
    # Qwen3-1.7B: ~1.4B non-embedding params + 0.31B tied embedding; Qwen3-8B: ~6.9B non-embedding
    assert 1.3e9 < QWEN3_1P7B.linear_params() < 1.5e9
    assert 6.7e9 < QWEN3_8B.linear_params() < 7.1e9


def test_quantized_weights_smaller_and_ordered():
    for m in (QWEN3_1P7B, QWEN3_8B):
        b16, w4, w3, w4pc = (weight_bytes(m, q) for q in (BF16, W4G128, W3G128, W4PC))
        assert w3 < w4 < b16 and w4pc < w4
    # 1.7B: BF16 LM head (0.62 GB) caps the W4 byte reduction well below 4x
    r = weight_bytes(QWEN3_1P7B, BF16) / weight_bytes(QWEN3_1P7B, W4G128)
    assert 2.0 < r < 3.5


def test_memory_feasibility_preflight():
    assert not memory_feasible(QWEN3_1P7B, b=64, L=16384)   # KV alone ~120 GB
    assert memory_feasible(QWEN3_1P7B, b=1, L=32768)
    assert memory_feasible(QWEN3_1P7B, b=8, L=16384)


def test_regimes():
    m = QWEN3_1P7B
    # short context, batch 1: quant draft much cheaper than sparse draft (weights dominate)
    cq = relative_costs(m, "quant", 1, 1024, 8)["c"]; cs = relative_costs(m, "sparse", 1, 1024, 8)["c"]
    assert cq < 0.6 and cs > 0.9
    # long context, large batch: KV dominates, sparse draft cheaper than quant draft
    cq = relative_costs(m, "quant", 32, 16384, 8)["c"]; cs = relative_costs(m, "sparse", 32, 16384, 8)["c"]
    assert cs < cq
    # combined is never more expensive than either
    for b, L in [(1, 1024), (8, 4096), (32, 16384)]:
        cc = relative_costs(m, "combined", b, L, 8)["c"]
        assert cc <= min(relative_costs(m, "quant", b, L, 8)["c"], relative_costs(m, "sparse", b, L, 8)["c"]) + 1e-9


def test_verification_cost_memory_bound_small_batch():
    assert relative_costs(QWEN3_1P7B, "quant", 1, 4096, 8)["v"] == pytest.approx(1.0, abs=1e-6)


def test_speedup_formula():
    assert iid_expected_R(0.0, 8) == 1.0
    assert iid_expected_R(1.0, 8) == 9.0
    assert speedup(iid_expected_R(0.9, 8), 8, 0.1, 1.0) == pytest.approx((1 - 0.9 ** 9) / 0.1 / 1.8)


def test_load_shape_fallback():
    assert load_shape("Qwen/Qwen3-1.7B", hf_home="/nonexistent") == QWEN3_1P7B
