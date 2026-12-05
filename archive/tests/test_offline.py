"""B2 gate (ii): offline draft logits == online teacher-forced draft logits (rounds 0, 1, 2 and a late round)."""
import pytest
import torch

from qspec_archive.offline import OfflineCfg, overlap_along_trace
from qspec_archive.drafts import Sampling, attach_state, _logits
from qspec_archive.sparse_attn import SparseConfig, SparseState
from test_drafts import tiny_qwen, perturbed


def online_teacher_forced_logits(target, draft, ids, prompt_len, k, sparse, cfg):
    """Round r: cache = target KV of positions < s_r; draft steps on trace tokens s_r..s_r+k-1."""
    from transformers import DynamicCache
    st = SparseState(SparseConfig(cfg.budget_ratio, cfg.num_min_budget)) if sparse else None
    attach_state(target, st)
    if draft is not target:
        attach_state(draft, st)
    T = len(ids); s0 = prompt_len - 1
    out = []
    cache = DynamicCache()
    if st: st.mode = "off"
    _logits(target, torch.tensor([ids[:s0]]), cache)
    s = s0
    first = True
    while s < T - 1:
        e = min(T - 1, s + k)
        if st: st.mode = "draft"
        for t in range(s, e):
            out.append(_logits(draft, torch.tensor([[ids[t]]]), cache)[-1])
        cache.crop(s)
        # "verification" of the round's k positions by the target (records scores), commit all
        if st: st.mode = "record"
        _logits(target, torch.tensor([ids[s:e]]), cache)
        if st:
            st.update_selection(cache.get_seq_length(), num_accepted=(e - s) - 1)
            st.mode = "off"
        s = e
    return torch.stack(out)


@pytest.mark.parametrize("name", ["quant", "sparse", "combined"])
def test_offline_matches_online(name):
    torch.manual_seed(0)
    t = tiny_qwen(); qm = perturbed(t, 1.0)
    draft = t if name == "sparse" else qm
    sparse = name != "quant"
    cfg = OfflineCfg(k=4, sparse=sparse, budget_ratio=0.1, num_min_budget=6, q_chunk=8, logit_chunk=16)
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 32, (70,), generator=g).tolist()
    prompt_len = 10
    off = overlap_along_trace(t, draft, ids, prompt_len, cfg, Sampling(), return_draft_logits=True)["draft_logits"]
    on = online_teacher_forced_logits(t, draft, ids, prompt_len, 4, sparse, cfg)
    assert off.shape == on.shape
    assert torch.allclose(off, on, atol=2e-4), (off - on).abs().max()
