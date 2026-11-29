"""Parallel token-ID CDF for post-nucleus FP32 probabilities on the 8B workload.

The first surviving sorted probability crosses 0.05 in at most 151936
entries. Even allowing 2% relative FP32 summation error, it exceeds 2^-24.
Renormalization after masking only increases it (with ample rounding margin).
Every positive output is therefore a multiple of 2^-47. In <=32 normalized
rows every partial sum is below 2^6, so it needs at most the 53 bits from
2^5 down to 2^-47 and fits the FP64 significand, irrespective of scan
order. Subtracting preceding rows recovers each original CDF exactly.
(P7 raised the row limit from 16 to 32 with this same argument.)
Residual distributions do not have this lower bound and use the original scan.
"""
import torch
from .real_sampling import _probabilities, _require, _uniforms, sample_uniform


MAX_ROWS = 32


def warped_sample_uniform(probs, uniforms, *, validate=True):
    if (probs.ndim != 2 or probs.shape[1] != 151936 or not 1 < probs.shape[0] <= MAX_ROWS
            or probs.dtype != torch.float32 or probs.device.type != 'cuda'):
        return sample_uniform(probs, uniforms, validate=validate)
    if validate:
        _probabilities(probs)
        _require(((probs == 0) | (probs >= 2**-24)).all(), 'Invalid post-nucleus bound')
    _uniforms(uniforms, (probs.shape[0],), probs.device)
    cdf = probs.double().reshape(-1).cumsum(0).view_as(probs)
    preceding = torch.nn.functional.pad(cdf[:-1, -1], (1, 0))
    cdf.sub_(preceding[:, None])
    total = cdf[:, -1]
    _require((total > 0).all(), 'Cannot sample zero mass')
    threshold = torch.minimum(uniforms.double() * total, torch.nextafter(total, torch.zeros_like(total)))
    result = torch.searchsorted(cdf, threshold.unsqueeze(-1).contiguous(), right=True).squeeze(-1)
    _require((result < probs.shape[1]).all(), 'Categorical CDF index overflow')
    return result
