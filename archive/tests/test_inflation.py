import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from qspec_archive.inflation import analyze, markdown, read_runs
from qspec.schemas import GenerationRecord, Provenance, write_jsonl


def record(pid, quant, length, *, sample=0, cap=1000, dataset="math500", engine="hf",
           correct=True, truncated=False, think=None):
    prov = Provenance("Qwen/Qwen3-1.7B", "pinned", quant, engine, "test", "commit", sample,
                      sampling=dict(temperature=.6, top_p=.95, top_k=20, max_new_tokens=cap))
    think = length // 2 if think is None else think
    return GenerationRecord(prov, f"{dataset}:{pid}", dataset, sample, quant, 20,
                            think, length - think, length, not truncated, truncated,
                            "42", correct, 2.0)


def comparison(result):
    return next(s["comparison_to_bf16"] for g in result["groups"] for s in g["settings"] if s["quant"] != "bf16")


def test_capped_descriptive_statistics_keep_incorrect_and_truncated_samples():
    records = [record(1, "bf16", 20, cap=100),
               record(2, "bf16", 100, cap=100, correct=False, truncated=True)]
    setting = analyze(records)["groups"][0]["settings"][0]
    assert setting["accuracy"] == .5 and setting["truncation_rate"] == .5
    assert setting["capped_length"] == {"mean": 60, "median": 60}
    assert setting["lengths"]["think_tokens"]["mean"] == 30
    assert setting["by_correctness"]["incorrect"]["mean"] == 100


@pytest.mark.parametrize("baseline,quantized,present", [(50, 100, True), (100, 105, False)])
def test_constant_ratios_and_strict_lower_bound_rule(baseline, quantized, present):
    records = [record(i, q, length) for i in range(3)
               for q, length in [("bf16", baseline), ("gptq-w4g128", quantized)]]
    c = comparison(analyze(records, n_bootstrap=1000))
    assert c["ratio"] == pytest.approx(quantized / baseline)
    assert c["ci95"] == pytest.approx([quantized / baseline] * 2)
    assert c["inflation_present"] is present


def test_bootstrap_clusters_problems_and_keeps_repeats_together():
    def rows(repeats):
        return [record(pid, q, length, sample=rep) for rep in range(repeats)
                for pid, q, length in [(1, "bf16", 100), (1, "gptq-w3g128", 200),
                                       (2, "bf16", 100), (2, "gptq-w3g128", 100)]]
    a = comparison(analyze(rows(2)))
    b = comparison(analyze(rows(20)))
    assert a["n_paired_problems"] == b["n_paired_problems"] == 2
    assert a["ratio"] == b["ratio"] == 1.5
    assert a["ci95"] == b["ci95"] == [1.0, 2.0]
    assert b["per_problem"][0]["setting_samples"] == 20


def test_pairing_uses_problem_means_and_reports_unmatched_coverage():
    rows = [record(1, "bf16", 10), record(1, "gptq-w4g128", 10),
            record(1, "gptq-w4g128", 30, sample=1), record(2, "bf16", 10),
            record(2, "gptq-w4g128", 10), record(3, "gptq-w4g128", 900)]
    c = comparison(analyze(rows))
    assert c["ratio"] == 1.5 and c["n_paired_problems"] == 2
    assert c["n_setting_only_problems"] == 1 and c["n_baseline_only_problems"] == 0
    assert c["per_problem"][0]["setting_mean"] == 20


@pytest.mark.parametrize("change", ["backend", "cap", "revision"])
def test_incompatible_protocols_do_not_share_a_bf16_baseline(change):
    base = record(1, "bf16", 50)
    q = record(1, "gptq-w4g128", 100)
    if change == "backend":
        q = replace(q, prov=replace(q.prov, engine="vllm"))
    elif change == "cap":
        q = replace(q, prov=replace(q.prov, sampling={**q.prov.sampling, "max_new_tokens": 2000}))
    else:
        q = replace(q, prov=replace(q.prov, model_revision="another"))
    result = analyze([base, q])
    assert len(result["groups"]) == 2
    assert comparison(result)["outcome"] == "matching BF16 baseline missing"


def test_benchmarks_and_years_remain_separate():
    rows = [record(i, q, length, dataset=dataset) for i in range(2)
            for dataset in ["math500", "aime2024", "aime2025-i", "aime2025-ii"]
            for q, length in [("bf16", 10), ("gptq-w4g128", 20)]]
    result = analyze(rows)
    assert {g["protocol"]["benchmark"] for g in result["groups"]} == {"MATH-500", "AIME 2024", "AIME 2025"}
    assert len(result["groups"]) == 3
    assert "AIME 2024" in markdown(result)


def test_zero_length_baselines_are_not_silently_dropped():
    c = comparison(analyze([record(1, "bf16", 10, think=0), record(1, "gptq-w4g128", 10)],
                           length_field="think_tokens"))
    assert c["ratio"] is None and c["ci95"] is None and not c["inflation_present"]
    assert c["zero_baseline_problem_ids"] == ["math500:1"]


def test_one_paired_problem_has_no_artificial_confidence_interval():
    c = comparison(analyze([record(1, "bf16", 10), record(1, "gptq-w4g128", 20)]))
    assert c["ratio"] == 2 and c["ci95"] is None and not c["inflation_present"]


def test_duplicate_records_and_interrupted_final_line(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    row = record(1, "bf16", 10)
    write_jsonl(a, [row]); write_jsonl(b, [row])
    rows, audit = read_runs([a, b])
    assert len(rows) == 1 and audit["duplicates_ignored"] == 1
    with b.open("a") as stream:
        stream.write('{"incomplete":')
    rows, audit = read_runs([a, b])
    assert len(rows) == 1 and audit["incomplete_tail_inputs"] == [str(b)]
    write_jsonl(b, [replace(row, wall_time_s=4)], append=False)
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        read_runs([a, b])


def test_invalid_flags_counts_and_missing_inputs_are_explicit(tmp_path):
    for bad in [record(1, "bf16", 10, truncated=True), record(1, "bf16", 1001),
                replace(record(1, "bf16", 10), answer_tokens=20)]:
        with pytest.raises(ValueError):
            analyze([bad])
    with pytest.raises(FileNotFoundError):
        read_runs([tmp_path / "not_started"])
    rows, audit = read_runs([tmp_path / "not_started"], allow_missing=True)
    result = analyze(rows)
    assert not result["groups"] and result["data_status"].startswith("pending")
    assert len(audit["missing_inputs"]) == 1
    json.dumps(result, allow_nan=False)


def test_cli_writes_json_and_markdown_from_canned_records(tmp_path):
    path, out = tmp_path / "records.jsonl", tmp_path / "summary"
    rows = [record(i, q, n) for i in range(3) for q, n in [("bf16", 10), ("gptq-w4g128", 20)]]
    write_jsonl(path, rows)
    script = Path(__file__).resolve().parents[1] / "scripts/analyze_inflation.py"
    subprocess.run([sys.executable, str(script), "--runs", str(path), "--out", str(out),
                    "--bootstrap-replicates", "1000"], check=True)
    result = json.loads((out / "inflation.json").read_text())
    assert comparison(result)["inflation_present"]
    assert "inflation present (capped protocol)" in (out / "inflation.md").read_text()
