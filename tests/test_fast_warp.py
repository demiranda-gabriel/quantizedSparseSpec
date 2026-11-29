"""CPU checks of the sort-free top-k/top-p warp.

The CPU sort is not stable, so the tie rule is checked here against the reference formula evaluated with a
stable sort (the CUDA behaviour); bitwise equality with the real reference on the GPU is checked by
scripts/p7_campaign/bench_warp.py and by every instrumented engine run.
"""
import pytest
import torch
from qspec.fast_warp import CANDIDATES, representable, sortfree, supported, warp_probs_sortfree
from qspec.spec import warp_probs


def stable_reference(logits, temperature, top_k, top_p):
    """qspec.spec.warp_probs with the only change that the full-row sort is stable."""
    logits = logits.float() / temperature
    kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
    logits = logits.masked_fill(logits < kth, float("-inf"))
    sorted_logits, sorted_idx = torch.sort(logits, descending=False, dim=-1, stable=True)
    cum = sorted_logits.softmax(-1).cumsum(-1)
    remove_sorted = cum <= (1 - top_p)
    remove_sorted[..., -1] = False
    remove = remove_sorted.scatter(-1, sorted_idx, remove_sorted)
    return logits.masked_fill(remove, float("-inf")).softmax(-1)

WARP = dict(temperature=.6, top_k=20, top_p=.95)


def logits(seed, rows=48, vocab=6000, scale=3., step=None, peak=0.):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((rows, vocab), generator=gen) * scale
    if peak:
        x[torch.arange(rows), torch.randint(0, vocab, (rows,), generator=gen)] += peak
    if step:
        x = (x / step).round() * step
    return x.bfloat16()


@pytest.mark.parametrize('kwargs', [dict(), dict(step=.25), dict(scale=1., step=.25), dict(peak=12., scale=1.5), dict(step=.5, scale=2.)])
def test_bitwise_equal_to_reference_including_ties(kwargs):
    ties = 0
    for seed in range(6):
        x = logits(seed, **kwargs)
        assert representable(x, **WARP) and not supported(x, **WARP)   # CPU inputs never take the fast path by themselves
        assert torch.equal(sortfree(x, **WARP), stable_reference(x, **WARP))
        assert torch.equal(warp_probs_sortfree(x, **WARP), warp_probs(x, **WARP))
        scaled = x.float() / WARP['temperature']
        kth = torch.topk(scaled, 20, dim=-1).values[..., -1:]
        ties += int((scaled >= kth).sum(-1).gt(20).sum())
    if kwargs.get('step'):
        assert ties > 0   # the quantized cases exercise ties at the top-k threshold


def test_nucleus_boundary_inside_a_tie_follows_stable_token_order():
    x = (-30. - .5 * torch.arange(5000.)).repeat(2, 1)   # distinct background values: no tie at the top-k threshold
    # One dominant token and equal-probability tail tokens: the 5% boundary cuts through the tied group.
    x[:, 4000] = 4.
    for token in (17, 911, 2500, 4999, 3):
        x[:, token] = 1.75
    reference = stable_reference(x, **WARP)
    kept = (reference[0] > 0).nonzero().flatten().tolist()
    assert 4000 in kept and len(kept) == 4          # some, not all, tied tokens are removed
    assert kept == sorted(kept) and set(kept) - {4000} == set(sorted({17, 911, 2500, 4999, 3})[-(len(kept) - 1):])   # lowest token ids go first
    assert torch.equal(sortfree(x, **WARP), reference)


@pytest.mark.parametrize('warp', [dict(temperature=0., top_k=20, top_p=.95), dict(temperature=.6, top_k=0, top_p=.95),
                                  dict(temperature=1., top_k=20, top_p=1.), dict(temperature=.3, top_k=CANDIDATES, top_p=.9)])
def test_unsupported_settings_use_the_reference(warp):
    x = logits(3)
    assert not representable(x, **warp)
    with pytest.raises(ValueError):
        sortfree(x, **warp)
    assert torch.equal(warp_probs_sortfree(x, **warp), warp_probs(x, **warp))


def test_narrow_vocabulary_and_other_shapes_use_the_reference():
    x = logits(4, vocab=512)
    assert not representable(x, **WARP)
    assert torch.equal(warp_probs_sortfree(x, **WARP), warp_probs(x, **WARP))
    y = logits(5).reshape(4, 12, 6000)
    assert torch.equal(warp_probs_sortfree(y, **WARP), warp_probs(y, **WARP))


def test_other_supported_settings_match():
    for warp in (dict(temperature=1., top_k=20, top_p=.95), dict(temperature=.3, top_k=20, top_p=.95), dict(temperature=.6, top_k=50, top_p=.8)):
        for seed in range(3):
            x = logits(10 + seed, step=.25)
            assert torch.equal(sortfree(x, **warp), stable_reference(x, **warp))


def test_too_many_threshold_ties_fail_loudly():
    x = torch.zeros((2, 5000)).bfloat16()
    with pytest.raises(ValueError, match='tie'):
        sortfree(x, **WARP)


def test_tie_free_rows_equal_the_real_reference():
    for seed in range(4):
        x = torch.randn((32, 6000), generator=torch.Generator().manual_seed(100 + seed)) * 3   # float32: no exact ties
        assert torch.equal(sortfree(x, **WARP), warp_probs(x, **WARP))


def test_flat_cdf_is_exact_for_32_warped_rows():
    """The arithmetic behind qspec.overhead_cdf.MAX_ROWS = 32 (the GPU function itself needs CUDA and the 8B vocabulary)."""
    from qspec.overhead_cdf import MAX_ROWS
    assert MAX_ROWS == 32
    gen = torch.Generator().manual_seed(7)
    x = (torch.randn((MAX_ROWS, 151936), generator=gen) * 3).bfloat16()
    probs = warp_probs(x, **WARP)
    assert bool(((probs == 0) | (probs >= 2**-24)).all())
    reference = probs.double().cumsum(-1)
    flat = probs.double().reshape(-1).cumsum(0).view_as(probs)
    flat.sub_(torch.nn.functional.pad(flat[:-1, -1], (1, 0))[:, None])
    assert torch.equal(flat, reference)
    # Any association gives the same sums: reversed accumulation of the full flat array reaches the same total.
    assert float(probs.double().flatten().flip(0).sum()) == float(probs.double().sum(-1).sum()) == float(flat[:, -1].sum())


def test_production_scan_tail_keeps_chunk_offsets():
    from qspec.fast_warp import SCAN_CHUNKS, scan_tail_width
    width = scan_tail_width(151936, SCAN_CHUNKS)
    assert width == 16768 and (151936 - width) % 1024 == 0
    x = logits(21, rows=8, vocab=40000, step=.25)
    full, tail = [], []
    a = sortfree(x, **WARP, _probe=full)
    b = sortfree(x, **WARP, scan_width=scan_tail_width(40000, 2), _probe=tail)
    assert torch.equal(a, b) and full[0].shape == tail[0].shape
    with pytest.raises(ValueError):
        scan_tail_width(2000, 4)


def test_compact_sampling_equals_the_full_row_cdf_search():
    from qspec.fast_warp import compact_sample_uniform
    from qspec.real_sampling import sample_uniform
    gen = torch.Generator().manual_seed(11)
    for kwargs in (dict(), dict(step=.25), dict(peak=12., scale=1.5), dict(scale=1., step=.25)):
        x = logits(31, rows=40, **kwargs)
        support = []
        probs = sortfree(x, **WARP, support=support)
        assert torch.equal(probs, stable_reference(x, **WARP))
        assert bool((probs.gather(-1, support[0]) > 0).sum(-1).eq((probs > 0).sum(-1)).all())   # the support covers every nonzero
        assert bool((support[0][:, 1:] > support[0][:, :-1]).all())
        draws = [torch.rand((40,), generator=gen, dtype=torch.float64) for _ in range(20)]
        draws += [torch.zeros(40, dtype=torch.float64), torch.full((40,), 1 - 2.0**-53, dtype=torch.float64)]
        # Thresholds exactly on CDF steps: u equal to a cumulative probability must pick the next token, as in the full row.
        cdf = probs.double().cumsum(-1)
        first = probs.argmax(-1)
        draws.append((cdf.gather(-1, first[:, None]).squeeze(-1) / cdf[:, -1]).clamp(0, 1 - 2.0**-53))
        for u in draws:
            assert torch.equal(compact_sample_uniform(probs, support[0], u), sample_uniform(probs, u))
        rows = torch.tensor([0, 7, 39])
        assert torch.equal(compact_sample_uniform(probs[rows], support[0][rows], draws[0][rows]), sample_uniform(probs[rows], draws[0][rows]))
    with pytest.raises(ValueError):
        compact_sample_uniform(probs, support[0][:5], draws[0])
    with pytest.raises(ValueError):
        compact_sample_uniform(probs, support[0], torch.full((40,), 1., dtype=torch.float64))
