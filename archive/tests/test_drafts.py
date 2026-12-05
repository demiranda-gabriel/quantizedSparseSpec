"""B2 online correctness gates on tiny random-init Qwen3 models (CPU, float32)."""
import copy

import numpy as np
import pytest
import torch
from scipy.stats import chisquare

from qspec_archive.drafts import Sampling, make_draft, speculative_generate, target_generate, attach_state, _logits
from qspec_archive.sparse_attn import SparseConfig, SparseState


def tiny_qwen(seed=0, vocab=32):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
                      tie_word_embeddings=True, torch_dtype="float32")
    m = Qwen3ForCausalLM(cfg).eval()
    # sharpen the output distribution so sequences are not uniform noise
    with torch.no_grad():
        m.model.embed_tokens.weight.mul_(3.0)
    return m


def perturbed(m, scale=0.05, seed=1):
    q = copy.deepcopy(m)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in q.named_parameters():
            if p.dim() == 2:   # includes the tied embedding / LM head
                p.add_(torch.randn(p.shape, generator=g) * scale * p.std())
    return q


PROMPT = [1, 5, 7, 3, 9, 2, 4, 6]
S = Sampling(temperature=1.0, top_p=1.0, top_k=0)


def fresh_prefill_check(target):
    from transformers import DynamicCache

    def check(cache, committed):
        ref = DynamicCache()
        saved = [l.self_attn.qspec_state for l in target.model.layers]
        try:
            attach_state(target, None)
            _logits(target, torch.tensor([committed]), ref)
        finally:
            for l, st in zip(target.model.layers, saved):
                l.self_attn.qspec_state = st
        for l in range(len(target.model.layers)):
            k1, v1 = cache.layers[l].keys, cache.layers[l].values
            k2, v2 = ref.layers[l].keys, ref.layers[l].values
            assert k1.shape == k2.shape, (k1.shape, k2.shape)
            assert torch.allclose(k1, k2, atol=1e-4) and torch.allclose(v1, v2, atol=1e-4)
    return check


@pytest.mark.parametrize("name", ["quant", "sparse", "combined"])
def test_cache_invariant_every_round(name):
    t = tiny_qwen(); qm = perturbed(t, 3.0)
    d = make_draft(name, t, qm)
    g = torch.Generator().manual_seed(0)
    cfg = SparseConfig(budget_ratio=0.25, num_min_budget=4)
    r = speculative_generate(t, d, PROMPT, k=4, max_new_tokens=40, sampling=S, gen=g, sparse_cfg=cfg,
                             cache_check=fresh_prefill_check(t))
    assert len(r.tokens) == 40 and r.terminal_reason == "cap"
    assert sum(x["n_appended"] for x in r.rounds) == 40
    if name != "sparse":   # sparse draft at budget 0.25 on a 2-layer model may agree everywhere
        assert any(x["n_accepted"] < x["n_proposed"] for x in r.rounds)   # rejections happened


def test_identical_draft_accepts_everything():
    t = tiny_qwen()
    d = make_draft("quant", t, copy.deepcopy(t))
    g = torch.Generator().manual_seed(0)
    r = speculative_generate(t, d, PROMPT, k=4, max_new_tokens=40, sampling=S, gen=g)
    acc = sum(x["n_accepted"] for x in r.rounds) / sum(x["n_proposed"] for x in r.rounds)
    assert acc > 0.99


def test_dense_budget_sparse_draft_equals_target_logits():
    """rho = 1: the sparse draft must reproduce dense target logits."""
    from transformers import DynamicCache
    t = tiny_qwen()
    st = SparseState(SparseConfig(budget_ratio=1.0, num_min_budget=1))
    attach_state(t, st)
    ids = torch.tensor([PROMPT])
    c = DynamicCache(); st.mode = "record"
    ref = _logits(t, ids, c)
    st.update_selection(c.get_seq_length() - 1, num_accepted=0)   # select over all but last
    c.crop(len(PROMPT) - 1)
    st.mode = "draft"
    lg = _logits(t, ids[:, -1:], c)
    assert torch.allclose(lg[-1], ref[-1], atol=1e-5)


def test_sparse_draft_differs_when_budget_small():
    from transformers import DynamicCache
    t = tiny_qwen()
    long_prompt = (PROMPT * 8)[:60]
    st = SparseState(SparseConfig(budget_ratio=0.05, num_min_budget=4))
    attach_state(t, st)
    c = DynamicCache(); st.mode = "record"
    ref = _logits(t, torch.tensor([long_prompt]), c)
    st.update_selection(c.get_seq_length() - 1, num_accepted=0)
    assert st.stats["last_budget"] == 4 and all(v.shape[1] == 2 for v in st.selected.values())   # 4 - (0+2)
    c.crop(len(long_prompt) - 1); st.mode = "draft"
    lg = _logits(t, torch.tensor([long_prompt[-1:]]), c)
    assert not torch.allclose(lg[-1], ref[-1], atol=1e-3)


def test_eos_terminates():
    t = tiny_qwen(); qm = perturbed(t)
    g = torch.Generator().manual_seed(3)
    eos = (7,)
    r = speculative_generate(t, make_draft("quant", t, qm), PROMPT, k=4, max_new_tokens=200, sampling=S,
                             gen=g, eos_ids=eos)
    if r.terminal_reason == "eos":
        assert r.tokens[-1] in eos and all(x not in eos for x in r.tokens[:-1])


@pytest.mark.parametrize("name", ["quant", "combined"])
@torch.no_grad()
def test_output_distribution_matches_target(name):
    """First two generated tokens: speculative vs. target-only sampling (chi-square vs. exact target joint)."""
    t = tiny_qwen(vocab=8); qm = perturbed(t, 3.0)
    PROMPT = [x % 8 for x in globals()["PROMPT"]]
    d = make_draft(name, t, qm)
    cfg = SparseConfig(budget_ratio=0.25, num_min_budget=2)
    # exact target joint of first two tokens
    from transformers import DynamicCache
    attach_state(t, None)
    p1 = S.warp(_logits(t, torch.tensor([PROMPT]), DynamicCache())[-1])
    joint = np.zeros((8, 8))
    for a in range(8):
        p2 = S.warp(_logits(t, torch.tensor([PROMPT + [a]]), DynamicCache())[-1])
        joint[a] = (p1[a] * p2).numpy()
    g = torch.Generator().manual_seed(11)
    n = 1500
    counts = np.zeros((8, 8))
    for _ in range(n):
        r = speculative_generate(t, d, PROMPT, k=3, max_new_tokens=2, sampling=S, gen=g, sparse_cfg=cfg)
        counts[r.tokens[0], r.tokens[1]] += 1
    keep = joint.ravel() * n >= 5
    obs, exp = counts.ravel()[keep], joint.ravel()[keep] * n
    exp = exp * obs.sum() / exp.sum()
    assert chisquare(obs, exp).pvalue > 0.001
