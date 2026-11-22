"""Exact speculative sampling (Leviathan et al., 2023), PLAN.md B1.

Pure functions over probability tensors, independent of any model, so exactness can be unit-tested.

Conventions
- `warp_probs` turns raw logits into the sampling distribution: temperature, then top-k, then top-p,
  in the same order as Hugging Face's default logits processors. Target and draft are warped
  identically; exactness holds with respect to the warped target distribution.
- One round: the draft proposed tokens x_1..x_n (n <= k) with warped draft distributions q_1..q_n;
  the target produced warped distributions p_1..p_{n+1} on the same prefixes (p_{n+1} is the
  distribution after all n proposals, used for the bonus token).
- `verify_round` returns the tokens to append. Cache invariant (PLAN.md B1): the last appended token
  (correction or bonus) has no KV yet; it is "pending" and becomes the first input of the next round.
- EOS: an accepted EOS ends generation (nothing after it is appended); a rejected EOS proposal does not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


def warp_probs(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0,
               top_p: float = 1.0) -> torch.Tensor:
    """logits [..., V] -> probabilities [..., V] in float32. temperature == 0 means greedy (one-hot)."""
    logits = logits.float()
    if temperature == 0.0:
        out = torch.zeros_like(logits)
        out.scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)
        return out
    logits = logits / temperature
    V = logits.shape[-1]
    if top_k and 0 < top_k < V:
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        # Same rule as HF TopPLogitsWarper: sort ascending, drop tokens whose cumulative prob <= 1 - top_p,
        # always keeping at least one token.
        sorted_logits, sorted_idx = torch.sort(logits, descending=False, dim=-1)
        cum = sorted_logits.softmax(-1).cumsum(-1)
        remove_sorted = cum <= (1 - top_p)
        remove_sorted[..., -1] = False
        remove = remove_sorted.scatter(-1, sorted_idx, remove_sorted)
        logits = logits.masked_fill(remove, float("-inf"))
    return logits.softmax(-1)


def overlap(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """beta = sum_x min(p(x), q(x)) along the last dim: the expected acceptance probability."""
    return torch.minimum(p, q).sum(-1)


def residual(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Normalized max(0, p - q). If p == q exactly (residual mass 0) fall back to p (never sampled then)."""
    r = (p - q).clamp_min(0)
    s = r.sum(-1, keepdim=True)
    return torch.where(s > 0, r / s.clamp_min(1e-30), p)


@dataclass
class RoundResult:
    appended: list            # tokens appended this round (accepted proposals, then correction or bonus)
    n_proposed: int
    n_accepted: int
    appended_correction: bool
    appended_bonus: bool
    terminal_reason: str      # "none" | "eos" | "cap"
    rejected_token: Optional[int]
    reject_pos: Optional[int]  # index in 0..n-1 of the rejected proposal


def verify_round(proposals: list, q: torch.Tensor, p: torch.Tensor, gen: torch.Generator,
                 eos_ids: tuple = (), max_append: Optional[int] = None) -> RoundResult:
    """Exact verification of one round.

    proposals: n proposed token ids. q: [n, V] warped draft probs. p: [n+1, V] warped target probs.
    max_append: remaining generation budget (cap); the round stops appending once it is reached.
    """
    n = len(proposals)
    assert q.shape[0] == n and p.shape[0] == n + 1, (q.shape, p.shape, n)
    budget = max_append if max_append is not None else n + 1
    if budget <= 0:
        raise ValueError("max_append must be positive (caller must stop before the cap)")
    appended: list = []
    eos = set(eos_ids)

    def _done(reason, n_acc, corr, bonus, rej=None, pos=None):
        return RoundResult(appended, n, n_acc, corr, bonus, reason, rej, pos)

    for i, x in enumerate(proposals):
        ratio = (p[i, x] / q[i, x].clamp_min(1e-30)).item() if q[i, x] > 0 else 0.0
        u = torch.rand((), generator=gen).item()
        if u < min(1.0, ratio):
            appended.append(int(x))
            if int(x) in eos:
                return _done("eos", i + 1, False, False)
            if len(appended) >= budget:
                return _done("cap", i + 1, False, False)
            continue
        # rejection: resample from the residual
        y = int(torch.multinomial(residual(p[i], q[i]), 1, generator=gen).item())
        appended.append(y)
        reason = "eos" if y in eos else ("cap" if len(appended) >= budget else "none")
        return _done(reason, i, True, False, int(x), i)
    # all accepted: bonus token from p_{n+1}
    y = int(torch.multinomial(p[n], 1, generator=gen).item())
    appended.append(y)
    reason = "eos" if y in eos else ("cap" if len(appended) >= budget else "none")
    return _done(reason, n, False, True)


def sample_round_toy(p_fn, q_fn, k: int, gen: torch.Generator, prefix: tuple = ()) -> list:
    """Run one speculative round with context-dependent toy distributions (for tests).

    p_fn(prefix) / q_fn(prefix) return 1-D probability vectors. The draft proposes k tokens
    autoregressively from q; the target scores the same prefixes.
    """
    props, qs, ps = [], [], []
    ctx = tuple(prefix)
    for _ in range(k):
        qv = q_fn(ctx)
        x = int(torch.multinomial(qv, 1, generator=gen).item())
        props.append(x); qs.append(qv); ps.append(p_fn(ctx))
        ctx = ctx + (x,)
    ps.append(p_fn(ctx))
    res = verify_round(props, torch.stack(qs), torch.stack(ps), gen)
    return res.appended
