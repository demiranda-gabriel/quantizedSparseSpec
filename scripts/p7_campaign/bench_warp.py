"""GPU check and microbenchmark: sort-free warp vs the original warp (bitwise equality, tie coverage, time).

Not a throughput claim. Usage: bench_warp.py --out DIR
"""
import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from qspec.spec import warp_probs
from qspec.overhead_cdf import warped_sample_uniform
from qspec.real_sampling import sample_uniform
from qspec.fast_warp import SCAN_CHUNKS, compact_sample_uniform, scan_tail_width, sortfree, warp_probs_sortfree

V = 151936
WARP = dict(temperature=.6, top_k=20, top_p=.95)
ROUNDS = 200   # 22,400 rows per kind
NARROW = (1, 2, 16, 32)   # scan tails of 1,408 / 2,432 / 16,768 / 33,152 elements


def cases(gen, rows, kind):
    x = torch.randn((rows, V), generator=gen, device='cuda') * {'bf16': 3., 'coarse': 3., 'peaked': 1.5, 'flat': 1.}[kind]
    if kind == 'peaked':
        x[torch.arange(rows, device='cuda'), torch.randint(0, V, (rows,), generator=gen, device='cuda')] += 12
    if kind in ('coarse', 'flat'):
        x = (x * 4).round() / 4      # many exact ties, including at the top-k threshold and the nucleus boundary
    return x.bfloat16()


def crossing(logits):
    """Rows whose nucleus boundary separates two equal values (the tie-order-sensitive case)."""
    x = logits.float() / WARP['temperature']
    kth = torch.topk(x, 20, dim=-1).values[..., -1:]
    s = torch.sort(x.masked_fill(x < kth, float('-inf')), dim=-1).values
    cum = s.softmax(-1).cumsum(-1)
    remove = cum <= (1 - WARP['top_p'])
    remove[..., -1] = False
    t = remove.sum(-1, keepdim=True)
    lo = s.gather(-1, (t - 1).clamp_min(0)).squeeze(-1)
    hi = s.gather(-1, t.clamp_max(V - 1)).squeeze(-1)
    finite = torch.isfinite(lo)
    return int((finite & (lo == hi)).sum()), int((x >= kth).sum(-1).gt(20).sum())


def timed(fn, x, n=30):
    for _ in range(5):
        fn(x, **WARP)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n):
        fn(x, **WARP)
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - start) / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device='cuda').manual_seed(20261129)
    equality = []
    narrow = {chunks: {} for chunks in NARROW}
    scans = {chunks: {} for chunks in NARROW}
    for kind in ('bf16', 'coarse', 'peaked', 'flat'):
        rows = equal = cross = tied = 0
        worst = 0.
        for _ in range(ROUNDS):
            x = cases(gen, 112, kind)
            ref = warp_probs(x, **WARP)
            new = warp_probs_sortfree(x, **WARP)
            same = (ref == new).all(-1)
            full_scan = []
            sortfree(x, **WARP, _probe=full_scan)
            for chunks in NARROW:
                tail_scan = []
                out = sortfree(x, **WARP, scan_width=scan_tail_width(V, chunks), _probe=tail_scan)
                narrow[chunks][kind] = narrow[chunks].get(kind, 0) + int((out == ref).all(-1).sum())
                # Stronger than equal outputs: the nucleus cumulative sums themselves are bitwise equal.
                scans[chunks][kind] = scans[chunks].get(kind, 0) + int((tail_scan[0] == full_scan[0]).all(-1).sum())
            rows += x.shape[0]
            equal += int(same.sum())
            worst = max(worst, float((ref - new).abs().max()))
            c, t = crossing(x)
            cross += c
            tied += t
        equality.append(dict(kind=kind, rows=rows, bitwise_equal_rows=equal, max_abs_difference=worst,
                             boundary_inside_tie_rows=cross, threshold_tie_rows=tied))
        print(equality[-1], flush=True)
    # Flat FP64 CDF for up to 32 warped rows (qspec.overhead_cdf): bitwise equal to the per-row scan, same sampled ids.
    cdf = []
    for rows in (2, 16, 17, 24, 32):
        equal_rows = total = same_ids = draws = 0
        for kind in ('bf16', 'coarse', 'peaked', 'flat'):
            for _ in range(20):
                probs = warp_probs(cases(gen, rows, kind), **WARP)
                reference = probs.double().cumsum(-1)
                flat = probs.double().reshape(-1).cumsum(0).view_as(probs)
                flat.sub_(torch.nn.functional.pad(flat[:-1, -1], (1, 0))[:, None])
                equal_rows += int((flat == reference).all(-1).sum())
                total += rows
                for u in (torch.rand((rows,), generator=gen, device='cuda', dtype=torch.float64), torch.zeros((rows,), device='cuda', dtype=torch.float64),
                          torch.full((rows,), 1 - 2.0**-53, device='cuda', dtype=torch.float64)):
                    same_ids += int((warped_sample_uniform(probs, u, validate=True) == sample_uniform(probs, u)).sum())
                    draws += rows
        cdf.append(dict(rows_per_call=rows, rows=total, bitwise_equal_cdf_rows=equal_rows, draws=draws, equal_sampled_ids=same_ids))
        print(cdf[-1], flush=True)
    # Compact draw from the candidate columns (production path): same ids as the full-row FP64 CDF search.
    compact = dict(draws=0, equal_sampled_ids=0)
    for rows in (8, 16, 32, 112):
        for kind in ('bf16', 'coarse', 'peaked', 'flat'):
            for _ in range(20):
                x = cases(gen, rows, kind)
                support = []
                probs = warp_probs_sortfree(x, **WARP, support=support)
                cdf_full = probs.double().cumsum(-1)
                edge = (cdf_full.gather(-1, probs.argmax(-1, keepdim=True)).squeeze(-1) / cdf_full[:, -1]).clamp(0, 1 - 2.0**-53)
                for u in (torch.rand((rows,), generator=gen, device='cuda', dtype=torch.float64), torch.zeros((rows,), device='cuda', dtype=torch.float64),
                          torch.full((rows,), 1 - 2.0**-53, device='cuda', dtype=torch.float64), edge):
                    compact['equal_sampled_ids'] += int((compact_sample_uniform(probs, support[0], u) == sample_uniform(probs, u)).sum())
                    compact['draws'] += rows
    print(compact, flush=True)
    sampling = []
    for rows in (8, 16, 32):
        x = cases(gen, rows, 'bf16')
        support = []
        probs = warp_probs_sortfree(x, **WARP, support=support)
        u = torch.rand((rows,), generator=gen, device='cuda', dtype=torch.float64)
        sampling.append(dict(rows=rows, full_row_ms=timed(lambda p, **kw: sample_uniform(p, u, validate=False), probs),
                             flat_ms=timed(lambda p, **kw: warped_sample_uniform(p, u, validate=False), probs),
                             compact_ms=timed(lambda p, **kw: compact_sample_uniform(p, support[0], u), probs)))
        print(sampling[-1], flush=True)
    timing = []
    for rows in (8, 16, 32, 56, 112, 160, 224):
        x = cases(gen, rows, 'bf16')
        timing.append(dict(rows=rows, original_ms=timed(warp_probs, x), sortfree_ms=timed(warp_probs_sortfree, x),
            **{'narrow%d_ms' % chunks: timed(lambda y, c=chunks, **kw: sortfree(y, **kw, scan_width=scan_tail_width(V, c)), x) for chunks in NARROW}))
        print(timing[-1], flush=True)
    status = 'PASS' if all(e['rows'] == e['bitwise_equal_rows'] for e in equality) and all(
        v == e['rows'] for table in (narrow, scans) for e in equality for k, v in table[SCAN_CHUNKS].items() if k == e['kind']) and all(
        c['rows'] == c['bitwise_equal_cdf_rows'] and c['draws'] == c['equal_sampled_ids'] for c in cdf) and compact['draws'] == compact['equal_sampled_ids'] else 'FAIL'
    (a.out / 'bench_warp.json').write_text(json.dumps(dict(status=status, torch=torch.__version__, device=torch.cuda.get_device_name(0),
        equality=equality, flat_cdf=cdf, compact_sampling=compact, sampling_timing=sampling, production_scan_chunks=SCAN_CHUNKS,
        note='PASS requires the production path and scan tail only; other scan tails are informational (a 1,408-element tail is known not to reproduce the full-width sums)', narrow_scan_bitwise_equal_rows={str(k): v for k, v in narrow.items()},
        narrow_scan_cumulative_sums_equal_rows={str(k): v for k, v in scans.items()}, timing=timing, scope='Synthetic BF16 logits; diagnostic microbenchmark, not a throughput claim'), indent=1) + '\n')
    print(narrow)
    print(scans)
    print(status)


if __name__ == '__main__':
    main()
