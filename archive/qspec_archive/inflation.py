"""A3: capped-length summaries and paired, problem-cluster bootstrap inference."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from qspec.schemas import GenerationRecord, SCHEMA_VERSION, from_json

BENCHMARKS = {"math500": "MATH-500", "aime2024": "AIME 2024",
              "aime2025-i": "AIME 2025", "aime2025-ii": "AIME 2025"}
LENGTH_FIELDS = ("total_tokens", "think_tokens", "answer_tokens")


def protocol(record: GenerationRecord) -> dict:
    p = record.prov
    cap = p.sampling.get("max_new_tokens")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise ValueError("Every record needs a positive sampling.max_new_tokens cap")
    return dict(benchmark=BENCHMARKS[record.dataset], model_id=p.model_id,
                model_revision=p.model_revision, engine=p.engine, engine_version=p.engine_version,
                act_dtype=p.act_dtype, kv_dtype=p.kv_dtype, cap=cap, sampling=p.sampling)


def validate(record: GenerationRecord) -> None:
    cap = protocol(record)["cap"]
    if record.prov.schema_version != SCHEMA_VERSION or record.quant != record.prov.quant_config:
        raise ValueError("Schema version or quantization provenance mismatch")
    for field in (*LENGTH_FIELDS, "prompt_tokens", "sample_idx"):
        value = getattr(record, field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Invalid {field}: {value!r}")
    if not 0 < record.total_tokens <= cap or record.think_tokens + record.answer_tokens != record.total_tokens:
        raise ValueError("Generated token counts do not match the capped protocol")
    if any(not isinstance(getattr(record, field), bool) for field in ("finished", "truncated", "correct")):
        raise ValueError("Completion and grading flags must be boolean")
    if record.finished == record.truncated or (record.truncated and record.correct):
        raise ValueError("Completion/truncation/grade flags are inconsistent")
    if not math.isfinite(record.wall_time_s) or record.wall_time_s < 0:
        raise ValueError("Invalid generation wall time")


def read_runs(paths: list[Path], *, allow_missing: bool = False) -> tuple[list[GenerationRecord], dict]:
    """Read committed, newline-complete samples without modifying running jobs."""
    records, seen = [], {}
    audit = dict(inputs=[], missing_inputs=[], incomplete_tail_inputs=[], duplicates_ignored=0)
    for requested in sorted(set(Path(path).resolve() for path in paths)):
        path = requested if requested.name.endswith(".jsonl") else requested / "records.jsonl"
        if not path.is_file():
            if not allow_missing:
                raise FileNotFoundError(path)
            audit["missing_inputs"].append(str(path))
            continue
        audit["inputs"].append(str(path))
        with path.open("rb") as stream:
            for line_no, line in enumerate(stream, start=1):
                if not line.endswith(b"\n"):
                    audit["incomplete_tail_inputs"].append(str(path))
                    break
                if not line.strip():
                    continue
                try:
                    record = from_json(GenerationRecord, line.decode())
                    validate(record)
                except (ValueError, TypeError, KeyError) as error:
                    raise ValueError(f"{path}:{line_no}: {error}") from error
                identity = (json.dumps(protocol(record), sort_keys=True), record.quant,
                            record.dataset, record.problem_id, record.sample_idx)
                canonical = asdict(record)
                if identity in seen:
                    if seen[identity] != canonical:
                        raise ValueError(f"Conflicting duplicate sample: {path}:{line_no}")
                    audit["duplicates_ignored"] += 1
                else:
                    seen[identity] = canonical
                    records.append(record)
    return records, audit


def _stats(values: list[float]) -> dict:
    return dict(mean=mean(values), median=median(values)) if values else dict(mean=None, median=None)


def setting_summary(records: list[GenerationRecord], cap: int, length_field: str) -> dict:
    result = dict(quant=records[0].quant, n_samples=len(records),
                  n_problems=len({r.problem_id for r in records}),
                  n_correct=sum(r.correct for r in records), accuracy=mean(r.correct for r in records),
                  n_truncated=sum(r.truncated for r in records), truncation_rate=mean(r.truncated for r in records),
                  source_counts={name: sum(r.dataset == name for r in records) for name in sorted({r.dataset for r in records})},
                  lengths={field: _stats([min(getattr(r, field), cap) for r in records]) for field in LENGTH_FIELDS})
    result["capped_length"] = result["lengths"][length_field]
    result["by_correctness"] = {
        name: dict(n_samples=len(subset), **_stats([min(getattr(r, length_field), cap) for r in subset]))
        for name, subset in [("correct", [r for r in records if r.correct]),
                             ("incorrect", [r for r in records if not r.correct])]
    }
    return result


def paired_comparison(records: list[GenerationRecord], baseline: list[GenerationRecord], *,
                      cap: int, length_field: str, n_bootstrap: int, seed: int) -> dict:
    q, b = defaultdict(list), defaultdict(list)
    for row in records:
        q[row.problem_id].append(min(getattr(row, length_field), cap))
    for row in baseline:
        b[row.problem_id].append(min(getattr(row, length_field), cap))
    common = sorted(q.keys() & b.keys())
    paired = [dict(problem_id=key, setting_samples=len(q[key]), baseline_samples=len(b[key]),
                   setting_mean=mean(q[key]), baseline_mean=mean(b[key])) for key in common]
    zero = [r["problem_id"] for r in paired if r["baseline_mean"] == 0]
    result = dict(n_paired_problems=len(common), n_setting_only_problems=len(q.keys() - b.keys()),
                  n_baseline_only_problems=len(b.keys() - q.keys()), per_problem=paired,
                  zero_baseline_problem_ids=zero, ratio=None, ci95=None, inflation_present=False,
                  outcome="insufficient paired data", bootstrap_seed=seed)
    # A ratio with a zero denominator is undefined; do not silently drop those problems.
    if not paired or zero:
        if zero:
            result["outcome"] = "undefined ratio (zero baseline length)"
        return result
    ratios = np.array([r["setting_mean"] / r["baseline_mean"] for r in paired], dtype=float)
    for row, ratio in zip(paired, ratios):
        row["ratio"] = float(ratio)
    result["ratio"] = float(ratios.mean())
    if len(paired) < 2:
        return result
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(ratios), size=(n_bootstrap, len(ratios)))
    lo, hi = np.quantile(ratios[indices].mean(axis=1), [0.025, 0.975])
    result["ci95"] = [float(lo), float(hi)]
    result["inflation_present"] = bool(lo > 1.05)
    result["outcome"] = "inflation present (capped protocol)" if lo > 1.05 else "inflation not established"
    return result


def analyze(records: list[GenerationRecord], *, length_field: str = "total_tokens",
            n_bootstrap: int = 5000, seed: int = 20261122) -> dict:
    if length_field not in LENGTH_FIELDS or n_bootstrap < 100:
        raise ValueError("Select a supported length field and at least 100 bootstrap replicates")
    cells = defaultdict(lambda: defaultdict(list))
    seen = set()
    for record in records:
        validate(record)
        key = json.dumps(protocol(record), sort_keys=True)
        identity = (key, record.quant, record.dataset, record.problem_id, record.sample_idx)
        if identity in seen:
            raise ValueError("Duplicate samples must be deduplicated by read_runs before analysis")
        seen.add(identity)
        cells[key][record.quant].append(record)
    groups = []
    for signature, settings in sorted(cells.items()):
        p = json.loads(signature)
        rows = []
        for quant in sorted(settings, key=lambda key: (key != "bf16", key)):
            values = settings[quant]
            row = setting_summary(values, p["cap"], length_field)
            if quant == "bf16":
                row["comparison_to_bf16"] = None
            elif "bf16" not in settings:
                row["comparison_to_bf16"] = dict(outcome="matching BF16 baseline missing",
                                                  inflation_present=False, ratio=None, ci95=None)
            else:
                group_seed = int.from_bytes(hashlib.sha256(
                    json.dumps([seed, signature, quant]).encode()).digest()[:8], "big")
                row["comparison_to_bf16"] = paired_comparison(
                    values, settings["bf16"], cap=p["cap"], length_field=length_field,
                    n_bootstrap=n_bootstrap, seed=group_seed)
            rows.append(row)
        groups.append(dict(protocol=p, settings=rows))
    return dict(data_status="measurements available" if records else "pending: no completed records",
                n_samples=len(records), length_field=length_field,
                estimand="mean over paired problems of setting mean capped length / BF16 mean capped length",
                bootstrap=dict(unit="problem (all repeated samples retained together)", replicates=n_bootstrap,
                               confidence=0.95, method="percentile", seed=seed, numpy=np.__version__),
                outcome_rule="inflation present iff lower 95% CI bound > 1.05; capped protocol only",
                groups=groups)


def markdown(report: dict) -> str:
    lines = ["# Capped-protocol token inflation", "", report["data_status"], "",
             f"Primary length: `{report['length_field']}`; mean/median include truncated samples.",
             "Ratios compare per-problem means; bootstrap resamples whole problems with repeats retained.",
             "Inflation is established only when the lower 95% CI bound exceeds 1.05.",
             "Claims concern the observed capped protocol. Thinking/answer lengths are also in inflation.json.", ""]
    for group in report["groups"]:
        p = group["protocol"]
        lines += [f"## {p['benchmark']} — {p['model_id']} — {p['engine']} {p['engine_version']} — cap {p['cap']}", "",
                  "| Setting | Samples / problems | Accuracy | Mean / median length | Truncated | Paired ratio [95% CI] | Outcome |",
                  "|---|---:|---:|---:|---:|---|---|"]
        for row in group["settings"]:
            c = row["comparison_to_bf16"]
            ratio = "—" if c is None or c["ratio"] is None else f"{c['ratio']:.3f}"
            if c and c["ci95"]:
                ratio += f" [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}] (n={c['n_paired_problems']})"
            outcome = "BF16 reference" if c is None else c["outcome"]
            length = row["capped_length"]
            lines.append(f"| {row['quant']} | {row['n_samples']} / {row['n_problems']} | {row['accuracy']:.1%} | "
                         f"{length['mean']:.1f} / {length['median']:.1f} | {row['truncation_rate']:.1%} | {ratio} | {outcome} |")
        lines.append("")
    audit = report.get("inputs", {})
    if audit.get("missing_inputs"):
        lines += ["Awaiting input records:", "", *[f"- `{path}`" for path in audit["missing_inputs"]], ""]
    if audit.get("incomplete_tail_inputs"):
        lines += ["Uncommitted trailing fragments were excluded; completed rows were retained.", ""]
    return "\n".join(lines) + "\n"
