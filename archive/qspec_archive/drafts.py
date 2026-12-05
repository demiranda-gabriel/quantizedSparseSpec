"""Draft constructions and the online speculative loop in Hugging Face (PLAN.md B2, online part).

Cache design (proposal + PLAN.md B2): one DynamicCache holds the *target's* KV for the committed prefix
minus the pending token. Within a round the draft appends its own temporary KV (quantized weights and/or
sparse attention) for the pending token and its proposals; the cache is then cropped back, the target
verifies [pending, x_1..x_k] (appending target KV), and the cache is cropped to the committed prefix.
The new correction/bonus token becomes the pending token (no extra forward pass).

Drafts
- "quant":    separate model with reconstructed (fake-quantized) BF16 weights, dense attention.
- "sparse":   the target model itself, attention restricted by PillarAttn selection (qspec_archive.sparse_attn).
- "combined": the quantized model with the same sparse attention.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Optional

import torch

from qspec.spec import warp_probs, verify_round
from qspec_archive.sparse_attn import SparseConfig, SparseState, register as register_attention


@dataclass
class Sampling:
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20

    def warp(self, logits):
        return warp_probs(logits, self.temperature, self.top_k, self.top_p)


def attach_state(model, state: Optional[SparseState]) -> None:
    """Point every attention module of `model` at the shared SparseState and switch it to qspec attention."""
    register_attention()
    model.config._attn_implementation = "qspec"
    for layer in model.model.layers:
        layer.self_attn.qspec_state = state
        if hasattr(layer.self_attn, "config"):
            layer.self_attn.config._attn_implementation = "qspec"


@dataclass
class DraftSpec:
    name: str                       # "quant" | "sparse" | "combined" | "none"
    model: Optional[torch.nn.Module]  # model used for drafting (target itself for "sparse")
    sparse: bool


def make_draft(name: str, target, quant_model=None) -> DraftSpec:
    if name == "sparse":
        return DraftSpec(name, target, True)
    if name in ("quant", "combined"):
        assert quant_model is not None, "quantized draft needs the reconstructed-weight model"
        return DraftSpec(name, quant_model, name == "combined")
    raise ValueError(name)


@dataclass
class GenResult:
    tokens: list
    rounds: list = field(default_factory=list)   # dicts with RoundRecord fields (minus provenance)
    terminal_reason: str = "none"
    wall_time_s: float = 0.0


def _logits(model, ids, cache):
    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    return out.logits[0].float()


@torch.no_grad()
def target_generate(target, prompt_ids: list, max_new_tokens: int, sampling: Sampling, gen: torch.Generator,
                    eos_ids=()) -> GenResult:
    """Reference autoregressive sampling with the same warper (used by tests and as the BF16 baseline in HF)."""
    from transformers import DynamicCache
    dev = next(target.parameters()).device
    cache = DynamicCache()
    attach_state(target, None)
    ids = torch.tensor([prompt_ids], device=dev)
    logits = _logits(target, ids, cache)[-1]
    out = []
    t0 = time.time()
    for _ in range(max_new_tokens):
        p = sampling.warp(logits)
        y = int(torch.multinomial(p.cpu(), 1, generator=gen))
        out.append(y)
        if y in eos_ids:
            return GenResult(out, terminal_reason="eos", wall_time_s=time.time() - t0)
        logits = _logits(target, torch.tensor([[y]], device=dev), cache)[-1]
    return GenResult(out, terminal_reason="cap", wall_time_s=time.time() - t0)


@torch.no_grad()
def speculative_generate(target, draft: DraftSpec, prompt_ids: list, k: int, max_new_tokens: int,
                         sampling: Sampling, gen: torch.Generator, eos_ids=(),
                         sparse_cfg: Optional[SparseConfig] = None, cache_check=None,
                         max_rounds: Optional[int] = None) -> GenResult:
    """Exact speculative sampling with a self-draft. Returns generated tokens and per-round statistics.

    cache_check(cache, committed_ids_without_pending) is an optional test hook called after every round.
    """
    from transformers import DynamicCache
    dev = next(target.parameters()).device
    state = SparseState(sparse_cfg or SparseConfig()) if draft.sparse else None
    attach_state(target, state)
    if draft.model is not target:
        attach_state(draft.model, state)

    cache = DynamicCache()
    eos = set(eos_ids)
    # prefill all but the last prompt token; the last one is the first pending token
    if len(prompt_ids) > 1:
        if state: state.mode = "off"
        _logits(target, torch.tensor([prompt_ids[:-1]], device=dev), cache)
    committed = list(prompt_ids[:-1])
    pending = prompt_ids[-1]
    out: list = []
    rounds: list = []
    t0 = time.time()
    terminal = "none"
    r_idx = 0
    while True:
        L = cache.get_seq_length()
        assert L == len(committed)
        remaining = max_new_tokens - len(out)
        n_prop = min(k, remaining)       # never propose beyond the cap
        # ---- draft ----
        if state: state.mode = "draft"
        props, qs = [], []
        x = pending
        for i in range(n_prop):
            lg = _logits(draft.model, torch.tensor([[x]], device=dev), cache)[-1]
            q = sampling.warp(lg)
            x = int(torch.multinomial(q.cpu(), 1, generator=gen))
            props.append(x); qs.append(q)
        cache.crop(L)                    # discard draft KV
        # ---- verify ----
        if state: state.mode = "record"
        lg = _logits(target, torch.tensor([[pending] + props], device=dev), cache)   # [n_prop+1, V]
        p = sampling.warp(lg)
        res = verify_round(props, torch.stack(qs).cpu() if qs else p[:0].cpu(), p.cpu(), gen,
                           eos_ids=tuple(eos), max_append=remaining)
        n_acc = res.n_accepted
        cache.crop(L + 1 + n_acc)        # KV valid for pending + accepted proposals
        committed += [pending] + props[:n_acc]
        out += res.appended
        ent = None
        if res.reject_pos is not None:
            pr = p[res.reject_pos].clamp_min(1e-30)
            ent = float(-(pr * pr.log()).sum())
        rounds.append(dict(round_idx=r_idx, context_len=L + 1, n_proposed=n_prop, n_accepted=n_acc,
                           appended_correction=res.appended_correction, appended_bonus=res.appended_bonus,
                           n_appended=len(res.appended), terminal_reason=res.terminal_reason,
                           rejected_token=res.rejected_token, target_entropy_at_rejection=ent))
        r_idx += 1
        if state:
            state.update_selection(cache.get_seq_length(), n_acc)
            state.mode = "off"
        if res.terminal_reason != "none":
            terminal = res.terminal_reason
            break
        if max_rounds is not None and r_idx >= max_rounds:
            terminal = "rounds"
            break
        # if the last appended token was an accepted proposal (only possible at cap/eos) we stopped above;
        # otherwise it is a correction/bonus token without KV: it becomes the pending token.
        pending = res.appended[-1]
        if cache_check is not None:
            cache_check(cache, committed)
    return GenResult(out, rounds, terminal, time.time() - t0)


def load_dense_quant(path, base_model: str, device="cuda"):
    """Load reconstructed (fake-quantized) BF16 weights with the UNQUANTIZED base config, so quantization
    metadata in the export cannot activate compression hooks (Codex T0.4 review)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    from qspec.runio import manifest_revision
    cfg = AutoConfig.from_pretrained(base_model, revision=manifest_revision(base_model))
    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")
    return AutoModelForCausalLM.from_pretrained(path, config=cfg, dtype=torch.bfloat16).to(device).eval()
