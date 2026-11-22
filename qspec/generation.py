"""Shared A1 selection, accounting, and resumable streaming output.

No model/framework imports at module import. One output directory belongs to one
immutable experiment; completed samples are the records.jsonl commit markers.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from qspec.data import (DATASETS, DEFAULT_DEV_SEED, Problem, format_prompt, hf_home,
                        load_benchmark, load_tokenizer, math_development_split, read_manifest)
from qspec.grade import grade_answer
from qspec.schemas import GenerationRecord, Provenance, to_json

PROJECT = Path(__file__).resolve().parents[2]
CODE = PROJECT / "code"


def sample_seed(base_seed: int, problem_id: str, sample_idx: int) -> int:
    key = json.dumps([base_seed, problem_id, sample_idx], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") & 0x7FFFFFFF


def select_problems(dataset: str, *, seed: int, limit: int | None = None,
                    cache_dir: str | Path | None = None) -> list[Problem]:
    if dataset == "pilot":
        dev, _ = math_development_split(load_benchmark("math500", cache_dir=cache_dir))
        math, _ = math_development_split(dev, size=20, seed=seed)
        rng = random.Random(seed)
        aime = rng.sample(load_benchmark("aime2024", cache_dir=cache_dir), 5)
        aime += rng.sample(load_benchmark("aime2025", cache_dir=cache_dir), 5)
        problems = sorted(aime, key=lambda p: p.problem_id) + math
    else:
        problems = load_benchmark(dataset, cache_dir=cache_dir)
    if limit is not None:
        if limit < 1 or limit > len(problems):
            raise ValueError(f"--problems must be between 1 and {len(problems)}")
        problems = problems[:limit]
    return problems


def split_token_counts(output_ids: list[int], close_think_ids: list[int]) -> tuple[int, int]:
    """Thinking includes the closing delimiter; answer includes any terminal EOS.

    With no closing delimiter, all output is counted as thinking. Counts always
    sum to the raw output-token count; no special tokens are silently removed.
    """
    if not close_think_ids:
        raise ValueError("Closing thinking delimiter must encode to at least one token")
    width = len(close_think_ids)
    for index in range(len(output_ids) - width + 1):
        if output_ids[index:index + width] == close_think_ids:
            split = index + width
            return split, len(output_ids) - split
    return len(output_ids), 0


def row_key(row: dict) -> tuple:
    return tuple(row[name] for name in ("problem_id", "dataset", "sample_idx", "quant"))


def atomic_json(path: Path, obj: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        stream.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_complete_rows(path: Path) -> list[dict]:
    """Repair only an interrupted final write; reject corruption in complete rows."""
    if not path.exists():
        return []
    rows = []
    with path.open("r+b") as stream:
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.truncate(position)
                break
            if line.strip():
                rows.append(json.loads(line))
    return rows


class RunWriter:
    """Recover a journaled token/record pair before admitting another sample."""

    def __init__(self, out: Path, config: dict):
        self.out = out.resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.lock = (self.out / ".run.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path = self.out / "config.json"
            if path.exists():
                old = json.loads(path.read_text())
                if old["experiment"] != config["experiment"]:
                    raise ValueError("Incompatible resume: use a new --out directory for changed inputs/settings/code")
            else:
                atomic_json(path, config)
            self.records = self._index(read_complete_rows(self.out / "records.jsonl"))
            self.tokens = self._index(read_complete_rows(self.out / "tokens.jsonl"))
            pending = self.out / "pending.json"
            if pending.exists():
                pair = json.loads(pending.read_text())
                self._finish_pair(pair["record"], pair["tokens"])
                pending.unlink()
            if self.records.keys() != self.tokens.keys():
                raise ValueError("Token/record mismatch without a recovery journal; refusing to skip incomplete samples")
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _index(rows: list[dict]) -> dict[tuple, dict]:
        result = {}
        for row in rows:
            key = row_key(row)
            if key in result:
                raise ValueError(f"Duplicate sample in JSONL: {key}")
            result[key] = row
        return result

    def _append(self, filename: str, row: dict) -> None:
        with (self.out / filename).open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _finish_pair(self, record: dict, tokens: dict) -> None:
        key = row_key(record)
        if row_key(tokens) != key:
            raise ValueError("Recovery journal has inconsistent sample IDs")
        for row, index, filename in [(tokens, self.tokens, "tokens.jsonl"),
                                     (record, self.records, "records.jsonl")]:
            if key in index:
                if index[key] != row:
                    raise ValueError(f"Recovery journal conflicts with {filename}: {key}")
            else:
                self._append(filename, row)
                index[key] = row

    def commit(self, record: GenerationRecord, tokens: dict) -> None:
        row = json.loads(to_json(record))
        if row_key(row) in self.records:
            raise ValueError("Cannot commit the same sample twice")
        if (record.prompt_tokens != len(tokens["prompt_token_ids"])
                or record.total_tokens != len(tokens["output_token_ids"])
                or record.think_tokens + record.answer_tokens != record.total_tokens):
            raise ValueError("Token accounting does not match the sidecar")
        atomic_json(self.out / "pending.json", {"record": row, "tokens": tokens})
        self._finish_pair(row, tokens)
        (self.out / "pending.json").unlink()

    def close(self) -> None:
        self.lock.close()


@dataclass
class Generated:
    token_ids: list[int]
    finish_reason: str  # stop | length
    wall_time_s: float


def generation_record(problem: Problem, prompt_ids: list[int], generated: Generated, *,
                      tokenizer: Any, prov: Provenance, sample_idx: int, tokens_path: Path,
                      max_new_tokens: int) -> tuple[GenerationRecord, dict]:
    if generated.finish_reason not in {"stop", "length"}:
        raise ValueError(f"Unexpected generation finish reason: {generated.finish_reason}")
    if not generated.token_ids or len(generated.token_ids) > max_new_tokens:
        raise ValueError("Invalid generated token count")
    truncated = generated.finish_reason == "length"
    thinking, answer = split_token_counts(
        generated.token_ids, tokenizer.encode("</think>", add_special_tokens=False))
    text = tokenizer.decode(generated.token_ids, skip_special_tokens=False)
    grade = grade_answer(problem.gold_answer, text, truncated=truncated)
    record = GenerationRecord(
        prov=prov, problem_id=problem.problem_id, dataset=problem.meta["dataset"],
        sample_idx=sample_idx, quant=prov.quant_config, prompt_tokens=len(prompt_ids),
        think_tokens=thinking, answer_tokens=answer, total_tokens=len(generated.token_ids),
        finished=not truncated, truncated=truncated, extracted_answer=grade.extracted_answer,
        correct=grade.correct, wall_time_s=generated.wall_time_s,
        token_ids_path=str(tokens_path.resolve()),
    )
    tokens = dict(problem_id=problem.problem_id, dataset=problem.meta["dataset"],
                  sample_idx=sample_idx, quant=prov.quant_config,
                  prompt_token_ids=prompt_ids, output_token_ids=generated.token_ids)
    return record, tokens


def summary(writer: RunWriter, expected: int) -> dict:
    rows = list(writer.records.values())
    seconds = sum(row["wall_time_s"] for row in rows)
    correct = sum(row["correct"] for row in rows)
    return dict(samples=len(rows), expected_samples=expected, complete=len(rows) == expected,
                correct=correct, accuracy=correct / len(rows) if rows else None,
                truncated=sum(row["truncated"] for row in rows),
                output_tokens=sum(row["total_tokens"] for row in rows),
                generation_seconds=seconds,
                generation_seconds_per_correct=seconds / correct if correct else None)


def parser(backend: str) -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=f"A1 {backend} BF16 generation; one resumable sample at a time")
    result.add_argument("--model", default="Qwen/Qwen3-1.7B")
    result.add_argument("--model-path", type=Path, default=None)
    result.add_argument("--quant", default="bf16")
    result.add_argument("--dataset", choices=["pilot", "all", "aime2025", *DATASETS], default="pilot")
    result.add_argument("--problems", type=int, default=None, help="Limit the selected ordered inputs")
    result.add_argument("--n-samples", type=int, default=1)
    result.add_argument("--batch-size", type=int, default=None, help="vLLM request chunk size (default 8); HF supports 1")
    result.add_argument("--seed", type=int, default=DEFAULT_DEV_SEED)
    result.add_argument("--max-new-tokens", type=int, default=16384)
    result.add_argument("--temperature", type=float, default=0.6)
    result.add_argument("--top-p", type=float, default=0.95)
    result.add_argument("--top-k", type=int, default=20)
    result.add_argument("--cache-dir", type=Path, default=None)
    result.add_argument("--out", type=Path, required=True)
    result.add_argument("--dry-run", action="store_true", help="Write plan.json from real data/tokenizers; do not load a model")
    result.add_argument("--smoke-first", action="store_true", help="Gate the run on a separate 0.6B / 3-problem / 32-token GPU smoke process")
    result.add_argument("--time-budget-s", type=float, default=2700, help="Stop between samples after this budget; 0 disables")
    result.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    result.add_argument("--max-model-len", type=int, default=None)
    result.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    return result


def _code_hash() -> str:
    paths = [CODE / "qspec" / name for name in ("generation.py", "generation_backends.py", "data.py", "grade.py", "schemas.py")]
    return hashlib.sha256(b"".join(path.read_bytes() for path in paths)).hexdigest()


def main(backend: str, argv: list[str] | None = None) -> None:
    args = parser(backend).parse_args(argv)
    args.batch_size = args.batch_size if args.batch_size is not None else (8 if backend == "vllm" else 1)
    if (args.n_samples < 1 or args.max_new_tokens < 1 or args.temperature <= 0
            or not 0 < args.top_p <= 1 or args.top_k < 1 or args.time_budget_s < 0 or args.batch_size < 1):
        raise ValueError("Invalid sample count, token cap, sampling parameters, or time budget")
    if backend == "hf" and args.batch_size != 1:
        raise ValueError("HF controls use --batch-size 1; batched generation is supported by vLLM")
    if args.device == "cpu" and (backend != "hf" or args.model != "Qwen/Qwen3-0.6B"):
        raise ValueError("CPU generation is permitted only for the 0.6B HF smoke test")
    home = hf_home(args.cache_dir)
    os.environ["HF_HOME"] = str(home)
    os.environ["HF_HUB_CACHE"] = str(home / "hub")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.dry_run:
        os.environ.setdefault("USE_TORCH", "0")
    manifest = read_manifest(home)
    revision = manifest["models"][args.model]["revision"]
    base_path = home / "hub" / ("models--" + args.model.replace("/", "--")) / "snapshots" / revision
    model_path = args.model_path
    if model_path is None:
        model_path = base_path if args.quant == "bf16" else (
            PROJECT / "models" / args.model.split("/")[-1] / args.quant / ("packed" if backend == "vllm" else "dense_bf16"))
    model_path = model_path.resolve()
    problems = select_problems(args.dataset, seed=args.seed, limit=args.problems, cache_dir=home)
    tokenizer = load_tokenizer(args.model, cache_dir=home)
    prompts = [format_prompt(problem, tokenizer, tokenize=True) for problem in problems]
    required_context = max(map(len, prompts)) + args.max_new_tokens
    context = args.max_model_len or required_context
    if context < required_context:
        raise ValueError("--max-model-len cannot truncate the prompt plus requested output cap")
    sampling = dict(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                    max_new_tokens=args.max_new_tokens, repetition_penalty=1.0)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CODE, text=True).strip()
    experiment = dict(backend=backend, engine_version=importlib.metadata.version("vllm" if backend == "vllm" else "transformers"),
                      model=args.model, model_revision=revision, model_path=str(model_path), quant=args.quant,
                      act_dtype="bfloat16", kv_dtype="bfloat16", sampling=sampling,
                      base_seed=args.seed, n_samples=args.n_samples, context=context, device=args.device,
                      batch_size=args.batch_size,
                      gpu_memory_utilization=args.gpu_memory_utilization, implementation_sha256=_code_hash(),
                      inputs=[dict(problem_id=p.problem_id, meta=p.meta, prompt_token_ids=ids)
                              for p, ids in zip(problems, prompts)])
    # Freeze the checkpoint configuration/export metadata when the checkpoint exists.
    experiment["checkpoint_metadata"] = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (model_path / "config.json", model_path.parent / "config_qspec.json") if path.is_file()}
    config = dict(experiment=experiment, code_commit=commit,
                  timing_scope="generation-call wall time including prefill; vLLM chunk time amortized equally per request; excludes setup, grading, disk IO",
                  token_accounting="raw output including specials; thinking through first </think>; answer includes terminal EOS")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        atomic_json(args.out / "plan.json", config)
        print(json.dumps(dict(dry_run=True, counts=dict(Counter(p.meta["dataset"] for p in problems)),
                              problems=len(problems), samples=len(problems) * args.n_samples,
                              max_model_len=context, model_path=str(model_path))), flush=True)
        return
    if not model_path.is_dir():
        raise FileNotFoundError(f"Checkpoint not ready: {model_path}")
    if args.quant != "bf16" and args.model_path is None and not (model_path.parent / "DONE").is_file():
        raise FileNotFoundError(f"Quantization export is not complete: {model_path.parent / 'DONE'}")
    writer = RunWriter(args.out, config)
    try:
        expected = len(problems) * args.n_samples
        complete = summary(writer, expected)
        if complete["complete"]:
            atomic_json(writer.out / "summary.json", complete)
            atomic_json(writer.out / "DONE", complete)
            print("All samples already committed; no model loaded.", flush=True)
            return
        if args.smoke_first:
            subprocess.run([
                sys.executable, str(CODE / "scripts" / f"gen_{backend}.py"),
                "--model", "Qwen/Qwen3-0.6B", "--quant", "bf16", "--dataset", "pilot",
                "--problems", "3", "--n-samples", "1", "--max-new-tokens", "32",
                "--seed", str(args.seed), "--cache-dir", str(home),
                "--out", str(writer.out / "A1_smoke"), "--time-budget-s", "0",
            ], check=True)
        from qspec.generation_backends import HFBackend, VLLMBackend
        runner = (HFBackend if backend == "hf" else VLLMBackend)(
            model_path, base_path, tokenizer, args, context)
        prov = Provenance(model_id=args.model, model_revision=revision, quant_config=args.quant,
                          engine=backend, engine_version=experiment["engine_version"],
                          code_commit=commit, seed=args.seed, sampling=sampling)
        started = time.monotonic()
        pending = [(problem, prompt_ids, sample_idx) for problem, prompt_ids in zip(problems, prompts)
                   for sample_idx in range(args.n_samples)
                   if (problem.problem_id, problem.meta["dataset"], sample_idx, args.quant) not in writer.records]
        for offset in range(0, len(pending), args.batch_size):
            if args.time_budget_s and time.monotonic() - started >= args.time_budget_s:
                atomic_json(writer.out / "summary.json", summary(writer, expected))
                print("Time budget reached between chunks; resume the same command.", flush=True)
                return
            chunk = pending[offset:offset + args.batch_size]
            seeds = [sample_seed(args.seed, problem.problem_id, idx) for problem, _, idx in chunk]
            outputs = (runner.generate_batch([ids for _, ids, _ in chunk], seeds) if backend == "vllm"
                       else [runner.generate(chunk[0][1], seeds[0])])
            if len(outputs) != len(chunk):
                raise RuntimeError("Generation backend returned the wrong request count")
            for (problem, prompt_ids, sample_idx), seed, generated in zip(chunk, seeds, outputs):
                record, tokens = generation_record(
                    problem, prompt_ids, generated, tokenizer=tokenizer, prov=replace(prov, seed=seed),
                    sample_idx=sample_idx, tokens_path=writer.out / "tokens.jsonl", max_new_tokens=args.max_new_tokens)
                writer.commit(record, tokens)
                atomic_json(writer.out / "summary.json", summary(writer, expected))
                print(json.dumps(dict(problem_id=problem.problem_id, sample_idx=sample_idx,
                                      total_tokens=record.total_tokens, correct=record.correct,
                                      truncated=record.truncated, wall_time_s=record.wall_time_s)), flush=True)
        atomic_json(writer.out / "DONE", summary(writer, expected))
    finally:
        writer.close()
