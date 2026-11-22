"""Pinned benchmark inputs and Qwen3 thinking prompts (T0.2).

Run scripts/prepare_data.py once on a networked login node. The revision manifest
and prepared datasets then make compute-node loading independent of the network.
This module never loads model weights and imports HF packages only when needed.
"""

from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Sequence

DEFAULT_DEV_SEED = 20261122
MATH_INSTRUCTION = r"Please reason step by step, and put your final answer within \boxed{}."
MODEL_IDS = ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B")


@dataclass(frozen=True)
class DatasetSpec:
    repo_id: str
    split: str
    config: str | None
    count: int
    question_column: str = "problem"


DATASETS = {
    "math500": DatasetSpec("HuggingFaceH4/MATH-500", "test", None, 500),
    "aime2024": DatasetSpec("HuggingFaceH4/aime_2024", "train", None, 30),
    "aime2025-i": DatasetSpec("opencompass/AIME2025", "test", "AIME2025-I", 15, "question"),
    "aime2025-ii": DatasetSpec("opencompass/AIME2025", "test", "AIME2025-II", 15, "question"),
}


class Problem(NamedTuple):
    problem_id: str
    problem: str
    gold_answer: str
    meta: dict[str, Any]


def hf_home(cache_dir: str | Path | None = None) -> Path:
    default = Path(__file__).resolve().parents[2] / "hf_cache"
    return Path(cache_dir or os.environ.get("HF_HOME", default)).expanduser().resolve()


def read_manifest(cache_dir: str | Path | None = None) -> dict:
    path = hf_home(cache_dir) / "qspec_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; run scripts/prepare_data.py first.")
    return json.loads(path.read_text())


def prepared_path(name: str, revision: str, cache_dir: str | Path | None = None) -> Path:
    if name not in DATASETS or not revision.isalnum():
        raise ValueError("Expected a supported benchmark name and a revision hash.")
    return hf_home(cache_dir) / "prepared" / name / revision


def normalize_rows(name: str, rows: Sequence[Mapping[str, Any]], revision: str) -> list[Problem]:
    """Map source columns to one stable, unique, deterministic input format."""
    spec = DATASETS[name]
    if len(rows) != spec.count:
        raise ValueError(f"{name}: expected {spec.count} problems, got {len(rows)}")
    problems = []
    for index, row in enumerate(rows, start=1):
        question, answer = row.get(spec.question_column), row.get("answer")
        if not isinstance(question, str) or not question.strip() or answer is None or not str(answer).strip():
            raise ValueError(f"{name} row {index}: missing question or answer")
        source_id = row.get("unique_id") if name == "math500" else row.get("id")
        if source_id is None and name in {"math500", "aime2024"}:
            raise ValueError(f"{name} row {index}: missing source ID")
        source_id = str(source_id) if source_id is not None else f"{index:02d}"
        meta = {
            "dataset": name, "source_id": source_id, "repo_id": spec.repo_id,
            "revision": revision, "split": spec.split, "config": spec.config,
        }
        if name == "math500":
            level = row.get("level")
            if isinstance(level, bool) or str(level) not in {"1", "2", "3", "4", "5"}:
                raise ValueError(f"{name} {source_id}: invalid level {level!r}")
            meta.update(level=int(level), subject=row.get("subject"))
        else:
            meta["year"] = 2024 if name == "aime2024" else 2025
        problems.append(Problem(f"{name}:{source_id}", question, str(answer), meta))
    ids = [p.problem_id for p in problems]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name}: duplicate source IDs")
    return sorted(problems, key=lambda p: p.problem_id)


def load_benchmark(name: str, *, cache_dir: str | Path | None = None,
                   revision: str | None = None, offline: bool = True) -> list[Problem]:
    """Load a prepared pinned split; online loading requires explicit opt-in.

    ``aime2025`` concatenates both exam configurations; ``all`` returns all 560.
    All four individual names are keys of DATASETS. Rows unpack as four-tuples.
    """
    if name in {"all", "aime2025"}:
        names = DATASETS if name == "all" else ("aime2025-i", "aime2025-ii")
        return [p for key in names for p in load_benchmark(
            key, cache_dir=cache_dir, revision=revision, offline=offline)]
    spec = DATASETS[name]
    home = hf_home(cache_dir)
    if revision is None:
        revision = read_manifest(home)["datasets"][spec.repo_id]["revision"]
    path = prepared_path(name, revision, home)
    from datasets import DownloadConfig, load_dataset, load_from_disk
    if path.is_dir():
        dataset = load_from_disk(str(path))
    elif offline:
        raise FileNotFoundError(f"Missing prepared split {path}; run scripts/prepare_data.py.")
    else:
        dataset = load_dataset(
            spec.repo_id, name=spec.config, split=spec.split, revision=revision,
            cache_dir=str(home / "datasets"),
            download_config=DownloadConfig(cache_dir=str(home / "downloads")),
        )
    return normalize_rows(name, list(dataset), revision)


def math_development_split(problems: Sequence[Problem], *, size: int = 100,
                           seed: int = DEFAULT_DEV_SEED) -> tuple[list[Problem], list[Problem]]:
    """Proportional level-stratified split using largest-remainder allocation.

    Sampling is independent of input order. Returned dev/held-out lists are
    sorted, disjoint, and exhaust the inputs. Gold answers do not affect sampling.
    """
    ordered = sorted(problems, key=lambda p: p.problem_id)
    if not ordered or not 0 <= size <= len(ordered):
        raise ValueError("Development size must be between zero and the input count.")
    if len({p.problem_id for p in ordered}) != len(ordered):
        raise ValueError("Duplicate problem IDs in development-split input.")
    groups = defaultdict(list)
    for problem in ordered:
        if problem.meta.get("dataset") != "math500" or problem.meta.get("level") not in range(1, 6):
            raise ValueError("Development split requires MATH-500 inputs with levels 1–5.")
        groups[problem.meta["level"]].append(problem)
    allocation, remainders = {}, {}
    for level, group in groups.items():
        allocation[level], remainders[level] = divmod(size * len(group), len(ordered))
    for level in sorted(groups, key=lambda level: (-remainders[level], level))[:size - sum(allocation.values())]:
        allocation[level] += 1
    rng = random.Random(seed)
    selected = {
        p.problem_id for level in sorted(groups)
        for p in rng.sample(groups[level], allocation[level])
    }
    return ([p for p in ordered if p.problem_id in selected],
            [p for p in ordered if p.problem_id not in selected])


def prompt_messages(problem: Problem | str) -> list[dict[str, str]]:
    question = problem.problem if isinstance(problem, Problem) else problem
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Prompt needs a nonempty problem statement.")
    return [{"role": "user", "content": f"{question.strip()}\n\n{MATH_INSTRUCTION}"}]


def format_prompt(problem: Problem | str, tokenizer: Any, *, tokenize: bool = False) -> Any:
    """Use the model's chat template, explicitly enabling Qwen3 thinking."""
    return tokenizer.apply_chat_template(
        prompt_messages(problem), tokenize=tokenize,
        add_generation_prompt=True, enable_thinking=True,
    )


def load_tokenizer(model_id: str = "Qwen/Qwen3-1.7B", *, cache_dir: str | Path | None = None,
                   offline: bool = True) -> Any:
    home = hf_home(cache_dir)
    revision = read_manifest(home)["models"][model_id]["revision"]
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(
        model_id, revision=revision, cache_dir=str(home / "hub"),
        local_files_only=offline,
    )
