"""Shared record formats (PLAN.md Section 1.2). Frozen: change only by agreement of both agents.

Every record carries a Provenance block. Records are written as JSON lines; per-position arrays are
plain lists. Use `write_jsonl` / `read_jsonl` for (de)serialization so the formats stay in one place.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional, Type, TypeVar

SCHEMA_VERSION = 1


@dataclass
class Provenance:
    model_id: str                      # e.g. "Qwen/Qwen3-1.7B"
    model_revision: str                # HF commit hash of the base model
    quant_config: str                  # "bf16" | "gptq-w4g128" | "gptq-w3g128" | "gptq-w4pc" | "gptq-w2g64" | ...
    engine: str                        # "vllm" | "hf" | "sparsespec"
    engine_version: str
    code_commit: str                   # git commit of final_project/code
    seed: int
    act_dtype: str = "bfloat16"
    kv_dtype: str = "bfloat16"
    sampling: dict = field(default_factory=dict)   # temperature, top_p, top_k, max_new_tokens
    draft_policy: dict = field(default_factory=dict)  # drafts only: cache + selection policy
    schema_version: int = SCHEMA_VERSION


@dataclass
class GenerationRecord:
    prov: Provenance
    problem_id: str
    dataset: str
    sample_idx: int
    quant: str
    prompt_tokens: int
    think_tokens: int
    answer_tokens: int
    total_tokens: int
    finished: bool
    truncated: bool
    extracted_answer: Optional[str]
    correct: bool
    wall_time_s: float
    token_ids_path: Optional[str] = None   # where the full generated token ids are stored (needed by Task B)


@dataclass
class OverlapRecord:
    """Offline diagnostic: beta_t = sum_x min(p_t(x), q_t(x)) along a BF16 trace (warped distributions)."""
    prov: Provenance
    problem_id: str
    draft: str            # "quant" | "sparse" | "combined"
    k: int
    budget: float         # sparsity fraction rho (1.0 = dense)
    bits: str             # quant setting of the draft weights ("bf16" for sparse-only)
    start_pos: int        # first trace position covered by the arrays (prompt length)
    beta: list = field(default_factory=list)
    target_entropy: list = field(default_factory=list)
    token_id: list = field(default_factory=list)
    context_len: list = field(default_factory=list)


@dataclass
class RoundRecord:
    """Online: one speculative round."""
    prov: Provenance
    problem_id: str
    draft: str
    k: int
    budget: float
    bits: str
    round_idx: int
    context_len: int              # committed length before the round (including pending token)
    n_proposed: int
    n_accepted: int
    appended_correction: bool
    appended_bonus: bool
    n_appended: int               # tokens actually appended this round
    terminal_reason: str          # "none" | "eos" | "cap"
    rejected_token: Optional[int]
    target_entropy_at_rejection: Optional[float]


@dataclass
class TimingRecord:
    prov: Provenance
    engine: str
    model: str
    quant: str
    attn: str                     # "dense" | "sparse"
    batch: int
    context_len: int
    k: int
    step: str                     # "draft" | "verify" | "target" | "select" | "repair" | "switch" | "round"
    latency_ms: float             # median
    p10: float
    p90: float
    n_repeats: int
    gpu: str
    peak_mem_gb: float


T = TypeVar("T")


def _from_dict(cls: Type[T], d: dict) -> T:
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in d:
            continue
        v = d[f.name]
        if f.name == "prov" and isinstance(v, dict):
            v = Provenance(**v)
        kwargs[f.name] = v
    return cls(**kwargs)


def to_json(rec: Any) -> str:
    return json.dumps(asdict(rec), separators=(",", ":"))


def from_json(cls: Type[T], line: str) -> T:
    return _from_dict(cls, json.loads(line))


def write_jsonl(path: str | Path, recs: Iterable[Any], append: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w") as fh:
        for r in recs:
            fh.write(to_json(r) + "\n")


def read_jsonl(path: str | Path, cls: Type[T]) -> Iterator[T]:
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield from_json(cls, line)
