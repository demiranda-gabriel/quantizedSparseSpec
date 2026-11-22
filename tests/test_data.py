import json
from collections import Counter
from unittest.mock import Mock

import pytest

from qspec.data import (DATASETS, MATH_INSTRUCTION, Problem, format_prompt,
                        load_benchmark, math_development_split, normalize_rows, prepared_path, prompt_messages)


def math_rows():
    # Unequal strata exercise rounding, rather than just five equal allocations.
    return [dict(unique_id=f"test/{i:03d}", problem=f"Problem {i}", answer=str(i),
                 level=level, subject="Algebra", solution="DO NOT PUT SOLUTIONS IN PROMPTS")
            for i, level in enumerate([1] * 43 + [2] * 77 + [3] * 101 + [4] * 129 + [5] * 150)]


def test_math_normalization_and_stable_order():
    rows = math_rows()
    problems = normalize_rows("math500", rows, "abc123")
    assert problems == normalize_rows("math500", rows[::-1], "abc123")
    problem_id, question, gold, meta = problems[0]
    assert (problem_id, question, gold) == ("math500:test/000", "Problem 0", "0")
    assert meta["revision"] == "abc123" and meta["split"] == "test"
    assert "solution" not in meta


@pytest.mark.parametrize("name", ["aime2024", "aime2025-i", "aime2025-ii"])
def test_aime_columns_ids_counts_and_leading_zero(name):
    spec = DATASETS[name]
    rows = [{spec.question_column: f"Question {i}", "answer": "007", "id": i}
            for i in range(spec.count)]
    problems = normalize_rows(name, rows, "abc123")
    assert len(problems) == spec.count
    assert problems[0].gold_answer == "007"
    assert all(p.problem_id.startswith(name + ":") for p in problems)
    assert problems == normalize_rows(name, rows[::-1], "abc123")


def test_aime2025_positional_ids_are_namespaced_by_exam():
    rows = [{"question": str(i), "answer": str(i)} for i in range(15)]
    first = normalize_rows("aime2025-i", rows, "abc123")
    second = normalize_rows("aime2025-ii", rows, "abc123")
    assert first[0].problem_id == "aime2025-i:01"
    assert not ({p.problem_id for p in first} & {p.problem_id for p in second})


def test_split_is_stratified_disjoint_reproducible_and_order_independent():
    problems = normalize_rows("math500", math_rows(), "abc123")
    dev, held_out = math_development_split(problems)
    assert (dev, held_out) == math_development_split(problems[::-1])
    assert len(dev) == 100 and len(held_out) == 400
    assert {p.problem_id for p in dev}.isdisjoint(p.problem_id for p in held_out)
    assert sorted(dev + held_out) == sorted(problems)
    assert Counter(p.meta["level"] for p in dev) == {1: 9, 2: 15, 3: 20, 4: 26, 5: 30}
    assert dev != math_development_split(problems, seed=3)[0]


@pytest.mark.parametrize("size", [0, 1, 499, 500])
def test_split_size_boundaries(size):
    problems = normalize_rows("math500", math_rows(), "abc123")
    dev, held_out = math_development_split(problems, size=size)
    assert len(dev) == size and len(held_out) == 500 - size


@pytest.mark.parametrize("size", [-1, 501])
def test_split_rejects_invalid_size(size):
    with pytest.raises(ValueError):
        math_development_split(normalize_rows("math500", math_rows(), "abc123"), size=size)


def test_bad_source_rows_do_not_silently_enter_benchmarks():
    rows = math_rows()
    with pytest.raises(ValueError, match="expected 500"):
        normalize_rows("math500", rows[:-1], "abc123")
    for field, value in [("answer", None), ("problem", ""), ("level", 6), ("unique_id", None)]:
        broken = [dict(row) for row in rows]
        broken[0][field] = value
        with pytest.raises(ValueError):
            normalize_rows("math500", broken, "abc123")
    rows[1]["unique_id"] = rows[0]["unique_id"]
    with pytest.raises(ValueError, match="duplicate"):
        normalize_rows("math500", rows, "abc123")


def test_prompt_uses_real_question_without_answer_and_explicit_thinking():
    tokenizer = Mock()
    problem = Problem("x", "What is two plus two?", "SECRET_GOLD", {"solution": "SECRET_SOLUTION"})
    format_prompt(problem, tokenizer)
    args, kwargs = tokenizer.apply_chat_template.call_args
    assert args[0] == [{"role": "user", "content": "What is two plus two?\n\n" + MATH_INSTRUCTION}]
    assert kwargs == dict(tokenize=False, add_generation_prompt=True, enable_thinking=True)
    assert "SECRET" not in str(args)
    format_prompt(problem, tokenizer, tokenize=True)
    assert tokenizer.apply_chat_template.call_args.kwargs["tokenize"] is True
    assert prompt_messages("  problem  ")[0]["content"].startswith("problem\n\n")
    with pytest.raises(ValueError):
        prompt_messages("  ")


def test_prepared_path_is_inside_selected_cache(tmp_path):
    assert prepared_path("math500", "abc123", tmp_path) == tmp_path / "prepared/math500/abc123"
    with pytest.raises(ValueError):
        prepared_path("math500", "../../escape", tmp_path)


def test_prepared_loader_uses_pinned_disk_data_without_hub_access(tmp_path, monkeypatch):
    import datasets
    revision = "abc123"
    source = DATASETS["math500"].repo_id
    (tmp_path / "qspec_manifest.json").write_text(json.dumps({
        "datasets": {source: {"revision": revision}}
    }))
    path = prepared_path("math500", revision, tmp_path)
    datasets.Dataset.from_list(math_rows()).save_to_disk(str(path))
    def forbidden_network(*args, **kwargs):
        pytest.fail("Prepared loader must not call load_dataset / the Hub")
    monkeypatch.setattr(datasets, "load_dataset", forbidden_network)
    first = load_benchmark("math500", cache_dir=tmp_path)
    assert first == load_benchmark("math500", cache_dir=tmp_path)
    assert len(first) == 500 and all(p.meta["revision"] == revision for p in first)
    with pytest.raises(FileNotFoundError, match="Missing prepared split"):
        load_benchmark("math500", cache_dir=tmp_path, revision="def456")
