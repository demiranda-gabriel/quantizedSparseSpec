"""PillarAttn-style sparse attention for the draft, emulated in PyTorch (PLAN.md B2).

Semantics mirror the pinned SparseSpec code (commit 5c9616c):
- Scores (serve/attention/backend.py, BatchAttentionScore): during verification, for each KV head, the
  normalized attention probabilities of the verified queries are averaged over the packed
  (query tokens x GQA heads) rows that can see each key.
- Budget (serve/request/kv_cache_ptr/pillar.py, get_select_metadata):
    token_budget = min(L, max(num_min_budget=128, ceil(L * budget_ratio=0.05)))
    n_recent = (num_accepted + 1) + 1  (SpecScheduler passes the round's output-token count, incl. the
                                        correction/bonus; get_select_metadata adds 1; always loaded)
    n_selected = max(0, token_budget - n_recent), chosen by top-k score among the other history positions.
  The draft attends to selected + recent history + the tokens it generates in the current round.
- Cold start (pillar.py, from_kv_cache): before the first completed verification, all history is loaded
  (dense). No prefill scores are collected.

State is kept per layer in a `SparseState` shared by the target (which records scores) and the draft
(which reads the selection). Selection indices are per (layer, kv_head).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class SparseConfig:
    budget_ratio: float = 0.05
    num_min_budget: int = 128


@dataclass
class SparseState:
    cfg: SparseConfig
    mode: str = "off"                 # "off" | "record" (target verification) | "draft"
    # per layer: [kv_heads, n_sel] long indices of selected history positions (None = dense / cold start)
    selected: dict = field(default_factory=dict)
    # per layer: [kv_heads, L_hist] mean-probability scores from the last verification
    scores: dict = field(default_factory=dict)
    hist_len: int = 0                 # history length L at the time of the last selection
    recent_start: int = 0             # history positions >= recent_start are always loaded
    round_start: int = 0              # cache positions >= round_start belong to the current round (draft KV)
    stats: dict = field(default_factory=dict)

    def budget(self, L: int) -> int:
        return min(L, max(self.cfg.num_min_budget, math.ceil(L * self.cfg.budget_ratio)))

    def update_selection(self, L: int, num_accepted: int) -> None:
        """Called after a verification committed `num_accepted` proposals (+1 correction/bonus) and the
        cache holds L history positions with target KV. Uses the scores recorded during that verification.

        Pinned-engine convention (Codex D2 finding): SpecScheduler passes num_accepted_tokens = number of output
        tokens of the round (accepted proposals + correction/bonus) and Pillar.get_select_metadata adds 1, so the
        recent window is num_accepted + 2 tokens."""
        n_recent = min(L, num_accepted + 2)
        token_budget = self.budget(L)
        n_sel = max(0, token_budget - n_recent)
        self.hist_len, self.recent_start = L, L - n_recent
        for layer, sc in self.scores.items():
            cand = sc[:, : self.recent_start]                       # exclude recent (always loaded)
            k = min(n_sel, cand.shape[1])
            self.selected[layer] = torch.topk(cand.float(), k, dim=-1).indices if k > 0 else \
                torch.empty(sc.shape[0], 0, dtype=torch.long, device=sc.device)
        self.stats["last_budget"] = token_budget
        self.stats["last_n_selected"] = n_sel

    def reset(self) -> None:
        self.selected.clear(); self.scores.clear(); self.hist_len = 0; self.recent_start = 0


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def key_mask_for_layer(state: SparseState, layer: int, kv_heads: int, k_len: int,
                       device) -> Optional[torch.Tensor]:
    """[kv_heads, k_len] bool: which key positions the draft may read. None = dense."""
    sel = state.selected.get(layer)
    if sel is None:
        return None   # cold start: dense history
    m = torch.zeros(kv_heads, k_len, dtype=torch.bool, device=device)
    m[:, state.recent_start:] = True          # recent history + current-round draft tokens (+ pending)
    if sel.numel():
        m.scatter_(1, sel.to(device), True)
    return m


def qspec_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """Attention function registered with transformers' AttentionInterface.

    query [b, Hq, q, d]; key/value [b, Hkv, k, d] (full cache incl. this step); attention_mask additive
    [b, 1, q, k] or None. Behaviour depends on module.qspec_state.mode.
    """
    state: SparseState = getattr(module, "qspec_state", None)
    layer = module.layer_idx
    b, Hq, q_len, d = query.shape
    Hkv, k_len = key.shape[1], key.shape[2]
    n_rep = Hq // Hkv
    scaling = scaling if scaling is not None else d ** -0.5

    k_full, v_full = _repeat_kv(key, n_rep), _repeat_kv(value, n_rep)
    mode = state.mode if state is not None else "off"
    if mode != "record":
        # fast path: SDPA with an explicit boolean mask (causal within the query block, sparse selection)
        qpos = torch.arange(k_len - q_len, k_len, device=query.device)[:, None]
        kpos = torch.arange(k_len, device=query.device)[None, :]
        allow = (kpos <= qpos)[None, None]                                              # [1, 1, q, k]
        if mode == "draft":
            km = key_mask_for_layer(state, layer, Hkv, k_len, query.device)
            if km is not None:
                allow = allow & km.repeat_interleave(n_rep, dim=0)[None, :, None, :]
        if attention_mask is not None and attention_mask.dtype == torch.bool:
            allow = allow & attention_mask[..., :k_len]
        out = torch.nn.functional.scaled_dot_product_attention(query, k_full, v_full, attn_mask=allow,
                                                               scale=scaling)
        return out.transpose(1, 2).contiguous(), None
    logits = torch.matmul(query.float(), k_full.float().transpose(-1, -2)) * scaling   # [b, Hq, q, k]
    # record mode (target verification): the returned attention output is the SAME SDPA computation as the other
    # modes (so the target distribution is identical across drafts); exact probabilities are computed separately,
    # only to produce PillarAttn scores.
    qpos = torch.arange(k_len - q_len, k_len, device=query.device)[:, None]
    kpos = torch.arange(k_len, device=query.device)[None, :]
    allow = (kpos <= qpos)[None, None]
    out = torch.nn.functional.scaled_dot_product_attention(query, k_full, v_full, attn_mask=allow, scale=scaling)
    logits = logits.masked_fill(~allow, float("-inf"))
    probs = logits.softmax(-1)
    # mean probability per key over (query tokens x GQA heads) rows that can see the key (causal):
    # SparseSpec divides by packed_qo_len = gqa * min(qo_len, kv_len - kv_idx). Rounded to float16 before top-k,
    # exactly like the pinned dump_logits buffer (primary emulation; an fp32 selector would be a labeled ablation).
    p = probs[0].reshape(Hkv, n_rep, q_len, k_len).sum(dim=(1, 2))             # [Hkv, k]
    kv_idx = torch.arange(k_len, device=query.device)
    denom = n_rep * torch.clamp(torch.minimum(torch.full_like(kv_idx, q_len), k_len - kv_idx), min=1)
    state.scores[layer] = (p / denom).to(torch.float16)
    return out.transpose(1, 2).contiguous(), None


def register() -> str:
    from transformers import AttentionInterface
    AttentionInterface.register("qspec", qspec_attention)
    return "qspec"
