"""Sort-free top-k/top-p warp that reproduces qspec.spec.warp_probs bit for bit on wide vocabularies.

The original sorts every [rows, V] row to apply the nucleus rule after top-k. After top-k only the
largest values are finite, so the ascending sorted row is known without a full sort: -inf padding
followed by the surviving values in ascending order. The same full-width softmax and cumsum are then
applied to that identical tensor, so the removal decisions are identical. torch.sort on a CUDA slice
wider than 4,096 elements is stable, so equal values keep ascending token order; the candidate order
below reproduces that rule (value ascending, then token index ascending). The CPU sort is not stable,
so CPU inputs always use the reference warp; scripts/p7_campaign/bench_warp.py checks bitwise equality
on the GPU (including rows whose nucleus boundary falls inside a tie) and instrumented engine runs
compare every warped row with the reference.

Rows with `candidates` or more values at or above the k-th value are not representable here; that
case raises (asynchronously on CUDA) instead of silently changing the distribution.
"""
from __future__ import annotations
import torch
from .spec import warp_probs

CANDIDATES = 128
SCAN_CHUNKS = 16   # production scan tail: vocab % 1024 + 16 * 1024 elements (16,768 for the 151,936-token vocabulary)
STABLE_SORT_MIN_WIDTH = 4097


def _require(condition, message):
    if condition.device.type == 'cuda':
        torch._assert_async(condition, message)
    elif not bool(condition):
        raise ValueError(message)


def scan_tail_width(vocab, chunks, block=1024):
    """A shorter row whose last elements keep their offsets inside `block`-sized reduction chunks."""
    width = vocab % block + block * chunks
    if chunks < 1 or width > vocab:
        raise ValueError('Invalid scan tail')
    return width


def supported(logits, temperature, top_k, top_p, candidates=CANDIDATES):
    return (logits.is_cuda and representable(logits, temperature, top_k, top_p, candidates))


def representable(logits, temperature, top_k, top_p, candidates=CANDIDATES):
    return (logits.ndim == 2 and temperature != 0.0 and bool(top_k) and 0 < top_k < candidates
            and top_p < 1.0 and logits.shape[-1] >= max(STABLE_SORT_MIN_WIDTH, 2 * candidates))


def warp_probs_sortfree(logits, temperature=1.0, top_k=0, top_p=1.0, *, candidates=CANDIDATES, support=None):
    """logits [rows, V] -> float32 probabilities, bitwise equal to warp_probs for supported inputs."""
    if not supported(logits, temperature, top_k, top_p, candidates):
        return warp_probs(logits, temperature, top_k, top_p)
    vocab = logits.shape[-1]
    tail = scan_tail_width(vocab, SCAN_CHUNKS) if vocab > 2 * SCAN_CHUNKS * 1024 else None
    return sortfree(logits, temperature, top_k, top_p, candidates, tail, support=support)


def sortfree(logits, temperature, top_k, top_p, candidates=CANDIDATES, scan_width=None, _probe=None, support=None):
    """The sort-free computation itself; equals the reference wherever the reference sort is stable."""
    if not representable(logits, temperature, top_k, top_p, candidates):
        raise ValueError('Unsupported input for the sort-free warp')
    logits = logits.float()
    logits = logits / temperature
    top = torch.topk(logits, candidates, dim=-1)
    kth = top.values[..., top_k - 1:top_k]
    masked = logits.masked_fill(logits < kth, float('-inf'))
    values = top.values.masked_fill(top.values < kth, float('-inf'))
    _require((values[..., -1] == float('-inf')).all(), 'Too many values tie with the top-k threshold for the sort-free warp')
    # Stable full-row order: value ascending, equal values by ascending token index.
    index, by_index = top.indices.sort(dim=-1)
    if support is not None:
        support.append(index)   # candidate token ids in ascending order; every nonzero output probability is among them
    ascending, order = torch.sort(values.gather(-1, by_index), dim=-1, stable=True)
    index = index.gather(-1, order)
    # Full width by default: the tensor equals the reference's sorted row, so softmax and cumsum agree bitwise.
    # A narrower scan_width keeps only the tail of that row (see scan_tail_width); zeros before it add nothing,
    # but equality then rests on the kernels' reduction layout and is an empirical, per-build property.
    width = logits.shape[-1] if scan_width is None else scan_width
    if not candidates <= width <= logits.shape[-1]:
        raise ValueError('Invalid scan width')
    sorted_logits = torch.full((logits.shape[0], width), float('-inf'), dtype=logits.dtype, device=logits.device)
    sorted_logits[..., -candidates:] = ascending
    cum = sorted_logits.softmax(-1).cumsum(-1)[..., -candidates:]
    if _probe is not None:
        _probe.append(cum)
    remove = cum <= (1 - top_p)
    remove[..., -1] = False
    masked.scatter_(-1, index, ascending.masked_fill(remove, float('-inf')))
    return masked.softmax(-1)


def compact_sample_uniform(probs, support, uniforms):
    """Categorical draw per row from the candidate columns only; equals the full-row FP64 CDF search.

    probs [rows, V] are warped FP32 rows whose nonzero entries all lie in support [rows, C] (ascending
    token ids). With top-p <= 0.95 and C <= 128 every positive probability is at least 0.05 / 128, hence
    a multiple of 2^-47, and a row sums to about 1: every partial sum is exact in FP64 in any order. The
    cumulative sums over the candidates therefore equal the full-row CDF at those tokens, the total is
    identical, and the first token whose CDF exceeds the threshold is the same token.
    """
    if probs.ndim != 2 or support.shape != (probs.shape[0], support.shape[-1]) or probs.dtype != torch.float32:
        raise ValueError('Compact sampling needs [rows, V] FP32 probabilities and [rows, C] candidates')
    if uniforms.shape != (probs.shape[0],) or uniforms.device != probs.device or not uniforms.is_floating_point():
        raise ValueError('Uniform geometry/device mismatch')
    _require((torch.isfinite(uniforms) & (uniforms >= 0) & (uniforms < 1)).all(), 'Uniform draws must lie in [0,1)')
    cdf = probs.gather(-1, support).double().cumsum(-1)
    total = cdf[:, -1]
    _require((total > 0).all(), 'Cannot sample zero mass')
    threshold = torch.minimum(uniforms.double() * total, torch.nextafter(total, torch.zeros_like(total)))
    position = torch.searchsorted(cdf, threshold.unsqueeze(-1).contiguous(), right=True)
    _require((position < support.shape[-1]).all(), 'Categorical CDF index overflow')
    return support.gather(-1, position.clamp_max(support.shape[-1] - 1)).squeeze(-1)
