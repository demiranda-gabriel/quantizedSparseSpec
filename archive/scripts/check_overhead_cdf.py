"""Fixed-input CUDA parity, including FP64 CDF boundaries and large cutoff ties."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from qspec.overhead_cdf import warped_sample_uniform
from qspec.real_sampling import sample_uniform
from qspec.spec import warp_probs
from qspec.sparsespec_build import assert_compute_node
from profile_sampling_8b import measure


def check(batch):
    checked = 0
    for rep in range(24):
        logits = torch.randn(batch, 151936, device='cuda', dtype=torch.bfloat16)
        if rep % 3 == 0:
            logits[:, :4096] = 15
        if rep % 3 == 1:
            logits[0].zero_()
        probs = warp_probs(logits, temperature=0.6, top_k=20, top_p=0.95)
        reference = probs.double().cumsum(-1)
        candidate = probs.double().flatten().cumsum(0).reshape_as(probs)
        candidate -= torch.nn.functional.pad(candidate[:-1, -1], (1, 0))[:, None]
        assert torch.equal(reference, candidate)
        assert ((probs == 0) | (probs >= 2**-24)).all()
        mode = probs.argmax(-1, keepdim=True)
        bounds = reference.gather(1, mode).flatten() / reference[:, -1]
        zeros, ones = torch.zeros_like(bounds), torch.ones_like(bounds)
        upper = torch.nextafter(ones, zeros)
        for draws in (zeros, upper, bounds.minimum(upper), torch.nextafter(bounds, zeros),
                      torch.rand_like(bounds)):
            assert torch.equal(sample_uniform(probs, draws), warped_sample_uniform(probs, draws))
            checked += batch
    return dict(rows_checked=checked, exact_cdf_entries=24*batch*151936,
                reference=measure(lambda: sample_uniform(probs, draws, validate=False)),
                candidate=measure(lambda: warped_sample_uniform(probs, draws, validate=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    assert_compute_node()
    torch.manual_seed(20261125)
    result = {batch: check(batch) for batch in (8, 16)}
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
