"""A100 component benchmark with Qwen3-8B shapes and synthetic BF16 logits."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from qspec.real_sampling import sample_uniform
from qspec.spec import warp_probs
from qspec.sparsespec_build import assert_compute_node


def measure(function):
    for _ in range(5):
        function()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    wall = time.perf_counter()
    start.record()
    for _ in range(50):
        function()
    end.record()
    end.synchronize()
    return dict(stream_ms=start.elapsed_time(end) / 50, wall_ms=(time.perf_counter()-wall)*20)


def profile(rows):
    logits = torch.randn(rows, 151936, device='cuda', dtype=torch.bfloat16)
    scaled = logits.float() / 0.6
    cutoff = scaled.topk(20).values[:, -1:]
    masked = scaled.masked_fill(scaled < cutoff, -torch.inf)
    values, indices = masked.sort()
    sorted_probs = values.softmax(-1)
    remove = sorted_probs.cumsum(-1) <= 0.05
    probs = warp_probs(logits, temperature=0.6, top_k=20, top_p=0.95)
    uniforms = torch.rand(rows, device='cuda', dtype=torch.float64)
    return {name: measure(function) for name, function in {
        'scale': lambda: logits.float() / 0.6,
        'kth': lambda: scaled.topk(20).values[:, -1:],
        'mask_k': lambda: scaled.masked_fill(scaled < cutoff, -torch.inf),
        'sort': lambda: masked.sort(),
        'sorted_softmax': lambda: values.softmax(-1),
        'cdf_and_compare': lambda: sorted_probs.cumsum(-1) <= 0.05,
        'scatter_mask': lambda: remove.scatter(-1, indices, remove),
        'softmax': lambda: masked.softmax(-1),
        'warp': lambda: warp_probs(logits, temperature=0.6, top_k=20, top_p=0.95),
        'categorical': lambda: sample_uniform(probs, uniforms, validate=False),
    }.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    assert_compute_node()
    torch.manual_seed(20261125)
    result = {rows: profile(rows) for rows in (8, 40, 16, 80)}
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / 'components.json').write_text(json.dumps(result, indent=2) + '\n')
