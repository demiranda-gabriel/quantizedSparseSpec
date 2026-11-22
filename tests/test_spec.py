"""B1 correctness gates: deterministic unit tests + calibrated statistical tests (PLAN.md B1)."""
import itertools

import numpy as np
import pytest
import torch
from scipy.stats import chisquare as _chisquare


def chisquare(obs, exp):
    obs = np.asarray(obs, dtype=float); exp = np.asarray(exp, dtype=float)
    return _chisquare(obs, exp * obs.sum() / exp.sum())

from qspec.spec import warp_probs, overlap, residual, verify_round, sample_round_toy


# ---------------- deterministic ----------------

def test_residual_and_overlap():
    p = torch.tensor([0.5, 0.3, 0.2]); q = torch.tensor([0.2, 0.3, 0.5])
    assert torch.allclose(overlap(p, q), torch.tensor(0.7))
    assert torch.allclose(residual(p, q), torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(residual(p, p), p)  # degenerate case falls back to p


def test_warper_matches_hf():
    from transformers.generation.logits_process import (LogitsProcessorList, TemperatureLogitsWarper,
                                                        TopKLogitsWarper, TopPLogitsWarper)
    torch.manual_seed(0)
    logits = torch.randn(4, 50) * 3
    procs = LogitsProcessorList([TemperatureLogitsWarper(0.6), TopKLogitsWarper(20), TopPLogitsWarper(0.95)])
    ref = procs(torch.zeros(4, 1, dtype=torch.long), logits.clone()).softmax(-1)
    ours = warp_probs(logits, 0.6, 20, 0.95)
    assert torch.allclose(ref, ours, atol=1e-6)


def test_q_equals_p_accepts_everything():
    g = torch.Generator().manual_seed(0)
    V, k = 10, 6
    p = torch.softmax(torch.randn(k + 1, V), -1)
    props = [int(torch.multinomial(p[i], 1, generator=g)) for i in range(k)]
    r = verify_round(props, p[:k].clone(), p, g)
    assert r.n_accepted == k and r.appended_bonus and len(r.appended) == k + 1


def _onehot(i, V):
    v = torch.zeros(V); v[i] = 1.0; return v


def test_reject_first_and_last():
    g = torch.Generator().manual_seed(0)
    V = 5
    # draft is certain of token 0, target never emits 0 -> rejection at position 0, correction != 0
    q = torch.stack([_onehot(0, V)] * 3); p = torch.stack([torch.tensor([0, .25, .25, .25, .25])] * 4)
    r = verify_round([0, 0, 0], q, p, g)
    assert r.n_accepted == 0 and r.reject_pos == 0 and r.appended_correction and r.appended[0] != 0
    assert len(r.appended) == 1
    # accept first two (p == q one-hot), reject the last
    q = torch.stack([_onehot(1, V), _onehot(2, V), _onehot(3, V)])
    p = torch.stack([_onehot(1, V), _onehot(2, V), _onehot(4, V), _onehot(0, V)])
    r = verify_round([1, 2, 3], q, p, g)
    assert r.appended == [1, 2, 4] and r.n_accepted == 2 and r.reject_pos == 2


def test_eos_semantics_and_cap():
    g = torch.Generator().manual_seed(0)
    V, EOS = 5, 4
    # accepted EOS terminates without a further token
    q = torch.stack([_onehot(1, V), _onehot(EOS, V), _onehot(2, V)])
    p = torch.stack([_onehot(1, V), _onehot(EOS, V), _onehot(2, V), _onehot(3, V)])
    r = verify_round([1, EOS, 2], q, p, g, eos_ids=(EOS,))
    assert r.appended == [1, EOS] and r.terminal_reason == "eos" and not r.appended_bonus
    # rejected EOS proposal does not terminate
    q = torch.stack([_onehot(EOS, V)]); p = torch.stack([_onehot(2, V), _onehot(3, V)])
    r = verify_round([EOS], q, p, g, eos_ids=(EOS,))
    assert r.appended == [2] and r.terminal_reason == "none"
    # cap
    q = torch.stack([_onehot(1, V)] * 3); p = torch.stack([_onehot(1, V)] * 4)
    r = verify_round([1, 1, 1], q, p, g, max_append=2)
    assert r.appended == [1, 1] and r.terminal_reason == "cap"


def test_k1():
    g = torch.Generator().manual_seed(1)
    p = torch.softmax(torch.randn(2, 7), -1); q = torch.softmax(torch.randn(1, 7), -1)
    r = verify_round([3], q, p, g)
    assert 1 <= len(r.appended) <= 2


# ---------------- statistical (seeded, calibrated) ----------------

N_TRIALS = 60_000   # 1% bias still detected (calibration test); login-node CPU budget


def _first_token_counts(sampler, V, n, seed):
    g = torch.Generator().manual_seed(seed)
    c = np.zeros(V, dtype=np.int64)
    for _ in range(n):
        c[sampler(g)] += 1
    return c


def _single_step_sampler(p, q, bias=0.0):
    def s(g):
        x = int(torch.multinomial(q, 1, generator=g))
        r = verify_round([x], q[None], torch.stack([p, p]), g)
        y = r.appended[0]
        if bias and torch.rand((), generator=g).item() < bias:
            y = 0   # deliberately biased sampler (calibration)
        return y
    return s


@pytest.fixture(scope="module")
def toy():
    torch.manual_seed(123)
    V = 8
    return V, torch.softmax(torch.randn(V), -1), torch.softmax(torch.randn(V) * 2, -1)


def test_first_token_distribution_exact(toy):
    V, p, q = toy
    c = _first_token_counts(_single_step_sampler(p, q), V, N_TRIALS, seed=1)
    assert chisquare(c, p.numpy() * N_TRIALS).pvalue > 0.01


def test_calibration_biased_sampler_fails(toy):
    V, p, q = toy
    c = _first_token_counts(_single_step_sampler(p, q, bias=0.01), V, N_TRIALS, seed=2)
    assert chisquare(c, p.numpy() * N_TRIALS).pvalue < 0.01


def test_multi_token_sequence_distribution():
    """Context-dependent toy LM, k=3 round: the distribution of the first 2 appended tokens must equal
    the target's joint distribution (rounds that append only one token are completed with target sampling)."""
    torch.manual_seed(7)
    V = 4
    Wp = torch.randn(V + 1, V) * 1.5; Wq = Wp + torch.randn(V + 1, V)   # draft = perturbed target

    def last(ctx): return ctx[-1] if ctx else V
    p_fn = lambda ctx: torch.softmax(Wp[last(ctx)], -1)
    q_fn = lambda ctx: torch.softmax(Wq[last(ctx)], -1)

    g = torch.Generator().manual_seed(3)
    n = 20_000
    counts = np.zeros((V, V))
    for _ in range(n):
        out = sample_round_toy(p_fn, q_fn, 3, g)
        if len(out) < 2:
            out = out + [int(torch.multinomial(p_fn(tuple(out)), 1, generator=g))]
        counts[out[0], out[1]] += 1
    expected = np.array([[p_fn(())[a].item() * p_fn((a,))[b].item() for b in range(V)] for a in range(V)])
    assert chisquare(counts.ravel(), expected.ravel() * n).pvalue > 0.01
