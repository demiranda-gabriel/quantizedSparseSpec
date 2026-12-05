"""Offline overlap beta_t along a target trace (PLAN.md B2 offline; diagnostic only).

Teacher-forced emulation of the online cache design on a fixed round grid:
- the trace's output region is split into rounds of k query positions: round r has queries s_r .. s_r+k-1
  (s_0 = prompt_len - 1, i.e. the first pending token is the last prompt token);
- a query in round r attends to TARGET keys/values of history positions j < s_r (all of them for the dense
  quantized draft; for sparse drafts only the PillarAttn selection + the previous round's k positions, which play
  the role of the "recent" window, k+1 tokens by the pinned convention), plus the DRAFT's own keys/values for
  s_r <= j <= t (in-round tokens);
- selection for round r uses the target's attention probabilities of the previous round's k queries over keys
  j < s_r, averaged as in SparseSpec (per KV head, over queries x GQA heads that can see the key); round 0 is a
  dense cold start.
NOTE: the fixed grid refreshes the selection every k tokens (refresh_tokens = k); the online loop refreshes after
k proposals + 1 correction/bonus token (k+1 when all are accepted). Offline overlap is a diagnostic, not a live
k-proposal run. The draft never builds quantized history KV. Only beta_t = sum_x min(p_t, q_t) (warped), target entropy and token
ids are kept; logits are processed in chunks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from qspec.spec import warp_probs


@dataclass
class OfflineCfg:
    k: int = 8
    sparse: bool = False
    budget_ratio: float = 0.05
    num_min_budget: int = 128
    q_chunk: int = 512          # queries per attention chunk (multiple of k)
    logit_chunk: int = 1024     # positions per LM-head chunk


class _Store:
    """Shared between the capture pass (target) and the draft pass."""
    def __init__(self):
        self.mode = "off"
        self.tq, self.tk, self.tv = {}, {}, {}      # target post-RoPE q/k/v per layer: [Hq|Hkv, T, d]
        self.cfg: Optional[OfflineCfg] = None
        self.s0 = 0                                  # first query position of the draft pass
        self.T = 0


STORE = _Store()


def _rep(x, n):
    return x if n == 1 else x.repeat_interleave(n, dim=0)


def offline_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    st = STORE
    layer = module.layer_idx
    scaling = scaling if scaling is not None else query.shape[-1] ** -0.5
    if st.mode == "capture":
        st.tq[layer], st.tk[layer], st.tv[layer] = query[0].detach(), key[0].detach(), value[0].detach()
        out = F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=scaling,
                                             enable_gqa=query.shape[1] != key.shape[1])
        return out.transpose(1, 2).contiguous(), None
    assert st.mode == "draft"
    cfg = st.cfg
    q = query[0]                        # [Hq, n, d], draft queries at positions s0 .. s0+n-1
    kd, vd = key[0], value[0]           # [Hkv, n, d], draft in-round keys
    Hq, n, d = q.shape
    Hkv = kd.shape[0]
    rep = Hq // Hkv
    Kt, Vt = st.tk[layer], st.tv[layer]  # [Hkv, T, d]
    Qt = st.tq[layer]                    # [Hq, T, d]
    k = cfg.k
    out = torch.empty_like(q)
    jpos = torch.arange(st.T, device=q.device)
    for c0 in range(0, n, cfg.q_chunk):
        c1 = min(n, c0 + cfg.q_chunk)
        pos = st.s0 + torch.arange(c0, c1, device=q.device)              # absolute query positions
        rnd = torch.div(pos - st.s0, k, rounding_mode="floor")            # round index
        s_r = st.s0 + rnd * k                                             # round start per query
        allow_t = jpos[None, :] < s_r[:, None]                            # [m, T] dense history
        allow_t = allow_t[None].expand(Hkv, -1, -1).clone()               # [Hkv, m, T]
        if cfg.sparse:
            for r in torch.unique(rnd).tolist():
                if r == 0:
                    continue                                              # cold start: dense
                sr = st.s0 + r * k
                L = sr
                budget = min(L, max(cfg.num_min_budget, math.ceil(L * cfg.budget_ratio)))
                n_q = min(k, L)                      # queries of the previous round's verification
                n_recent = min(k + 1, L)             # pinned convention: output tokens (k) + 1
                n_sel = max(0, budget - n_recent)
                # scores from the previous round's k target queries (positions sr-k .. sr-1) over keys < sr
                qq = Qt[:, sr - n_q: sr].float()                                # [Hq, n_q, d]
                lg = torch.matmul(qq, _rep(Kt[:, :sr], rep).float().transpose(-1, -2)) * scaling
                qp = torch.arange(sr - n_q, sr, device=q.device)[:, None]
                lg = lg.masked_fill(jpos[None, :sr] > qp, float("-inf"))
                pr = lg.softmax(-1).reshape(Hkv, rep, n_q, sr).sum(dim=(1, 2))   # [Hkv, sr]
                kv_idx = torch.arange(sr, device=q.device)
                denom = rep * torch.clamp(torch.minimum(torch.full_like(kv_idx, n_q), sr - kv_idx), min=1)
                sc = (pr / denom).to(torch.float16)[:, : sr - n_recent]   # fp16 like pinned dump_logits
                m = torch.zeros(Hkv, st.T, dtype=torch.bool, device=q.device)
                m[:, sr - n_recent: sr] = True
                if n_sel > 0 and sc.shape[1] > 0:
                    m.scatter_(1, torch.topk(sc, min(n_sel, sc.shape[1]), dim=-1).indices, True)
                rows = (rnd == r).nonzero(as_tuple=True)[0]
                allow_t[:, rows] = m[:, None, :]
        qc = q[:, c0:c1].float()                                             # [Hq, m, d]
        lt = torch.matmul(qc, _rep(Kt, rep).float().transpose(-1, -2)) * scaling       # [Hq, m, T]
        lt = lt.masked_fill(~_rep(allow_t, rep), float("-inf"))
        # in-round draft keys: positions s_r .. t (indices relative to the draft pass)
        rel = torch.arange(n, device=q.device)
        rs = (rnd * k)                                                        # round start, relative
        allow_d = (rel[None, :] >= rs[:, None]) & (rel[None, :] <= (pos - st.s0)[:, None])   # [m, n]
        ld = torch.matmul(qc, _rep(kd, rep).float().transpose(-1, -2)) * scaling        # [Hq, m, n]
        ld = ld.masked_fill(~allow_d[None], float("-inf"))
        p = torch.cat([lt, ld], dim=-1).softmax(-1)
        o = torch.matmul(p[..., : st.T], _rep(Vt, rep).float()) + torch.matmul(p[..., st.T:], _rep(vd, rep).float())
        out[:, c0:c1] = o.to(q.dtype)
    return out.transpose(0, 1)[None].contiguous(), None


def _set_attn(model, name):
    model.config._attn_implementation = name
    for layer in model.model.layers:
        if hasattr(layer.self_attn, "config"):
            layer.self_attn.config._attn_implementation = name


def register():
    from transformers import AttentionInterface
    AttentionInterface.register("qspec_offline", offline_attention)


def _chunked_probs(model, hidden, sampling, chunk):
    """Warped probabilities and raw-entropy per position, chunked over positions. hidden [n, H]."""
    outs = []
    for c0 in range(0, hidden.shape[0], chunk):
        lg = model.lm_head(hidden[c0: c0 + chunk]).float()
        outs.append(warp_probs(lg, sampling.temperature, sampling.top_k, sampling.top_p))
    return outs


@torch.no_grad()
def overlap_along_trace(target, draft_model, ids: list, prompt_len: int, cfg: OfflineCfg, sampling,
                        return_draft_logits: bool = False) -> dict:
    """Return dict(beta, target_entropy, token_id, context_len) for positions predicting tokens prompt_len..T-1."""
    register()
    dev = next(target.parameters()).device
    T = len(ids)
    x = torch.tensor([ids], device=dev)
    STORE.tq.clear(); STORE.tk.clear(); STORE.tv.clear()
    STORE.cfg, STORE.T, STORE.s0 = cfg, T, prompt_len - 1
    # 1) target capture pass (full trace)
    _set_attn(target, "qspec_offline"); STORE.mode = "capture"
    h_t = target.model(input_ids=x, use_cache=False).last_hidden_state[0, prompt_len - 1: T - 1]
    # 2) draft pass over the output region only (positions s0 .. T-2), history from target K/V
    _set_attn(draft_model, "qspec_offline"); STORE.mode = "draft"
    pos = torch.arange(prompt_len - 1, T - 1, device=dev)[None]
    h_d = draft_model.model(input_ids=x[:, prompt_len - 1: T - 1], position_ids=pos,
                            use_cache=False).last_hidden_state[0]
    STORE.mode = "off"
    beta, ent, dl = [], [], []
    for c0 in range(0, h_t.shape[0], cfg.logit_chunk):
        lt = target.lm_head(h_t[c0: c0 + cfg.logit_chunk]).float()
        ld = draft_model.lm_head(h_d[c0: c0 + cfg.logit_chunk]).float()
        if return_draft_logits:
            dl.append(ld.cpu())
        p = warp_probs(lt, sampling.temperature, sampling.top_k, sampling.top_p)
        q = warp_probs(ld, sampling.temperature, sampling.top_k, sampling.top_p)
        beta.append(torch.minimum(p, q).sum(-1).cpu())
        lp = lt.log_softmax(-1)
        ent.append(-(lp.exp() * lp).sum(-1).cpu())
    STORE.tq.clear(); STORE.tk.clear(); STORE.tv.clear()
    res = dict(beta=torch.cat(beta).tolist(), target_entropy=torch.cat(ent).tolist(),
               token_id=ids[prompt_len:T], context_len=list(range(prompt_len, T)))
    if return_draft_logits:
        res["draft_logits"] = torch.cat(dl)
    return res
