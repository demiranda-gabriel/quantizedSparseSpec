import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from qspec.data import Problem
from qspec.generation import (Generated, RunWriter, generation_record, read_complete_rows,
                              sample_seed, select_problems, split_token_counts, summary)
from qspec.schemas import Provenance


class CannedTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert text == "</think>"
        return [12]

    def decode(self, ids, skip_special_tokens=False):
        assert skip_special_tokens is False
        return r"<think>work</think>\boxed{42}<|im_end|>"


def pair(tmp_path, *, reason="stop", sample_idx=0):
    prov = Provenance("Qwen/Qwen3-1.7B", "abc", "bf16", "hf", "4.57.6", "commit", 123)
    problem = Problem("math500:1", "Question", "42", {"dataset": "math500"})
    return generation_record(problem, [1, 2], Generated([10, 11, 12, 13, 14], reason, 2.5),
                             tokenizer=CannedTokenizer(), prov=prov, sample_idx=sample_idx,
                             tokens_path=tmp_path / "tokens.jsonl", max_new_tokens=5)


def test_raw_token_counts_and_multitoken_delimiter():
    assert split_token_counts([1, 2, 3, 4, 5], [3]) == (3, 2)
    assert split_token_counts([1, 2, 3, 4, 5], [2, 3]) == (3, 2)
    assert split_token_counts([1, 2], [3]) == (2, 0)
    assert split_token_counts([], [3]) == (0, 0)
    assert split_token_counts([3, 3, 4], [3]) == (1, 2)
    with pytest.raises(ValueError):
        split_token_counts([1], [])


def test_canned_record_and_required_trace_fields(tmp_path):
    record, tokens = pair(tmp_path)
    assert record.correct and record.finished and not record.truncated
    assert (record.prompt_tokens, record.think_tokens, record.answer_tokens, record.total_tokens) == (2, 3, 2, 5)
    assert record.extracted_answer == "42" and record.wall_time_s == 2.5
    assert record.token_ids_path == str((tmp_path / "tokens.jsonl").resolve())
    assert set(tokens) == {"problem_id", "dataset", "sample_idx", "quant", "prompt_token_ids", "output_token_ids"}
    assert tokens["output_token_ids"] == [10, 11, 12, 13, 14]


def test_cap_cannot_be_credited_even_with_correct_box(tmp_path):
    record, _ = pair(tmp_path, reason="length")
    assert record.truncated and not record.finished and not record.correct


def test_invalid_finish_reason_is_not_recorded_as_success(tmp_path):
    with pytest.raises(ValueError, match="finish reason"):
        pair(tmp_path, reason="abort")


def test_stable_per_sample_seeds():
    assert sample_seed(5, "aime:1", 0) == sample_seed(5, "aime:1", 0)
    assert len({sample_seed(5, "aime:1", i) for i in range(50)}) == 50
    assert sample_seed(5, "aime:1", 0) != sample_seed(5, "aime:2", 0)
    assert sample_seed(5, "aime:1", 0) != sample_seed(6, "aime:1", 0)
    assert 0 <= sample_seed(5, "aime:1", 0) < 2**31


def test_writer_flushes_samples_and_skips_committed_keys(tmp_path):
    config = {"experiment": {"seed": 0}}
    record, tokens = pair(tmp_path)
    writer = RunWriter(tmp_path, config)
    writer.commit(record, tokens)
    assert len(read_complete_rows(tmp_path / "records.jsonl")) == 1
    assert len(read_complete_rows(tmp_path / "tokens.jsonl")) == 1
    assert not (tmp_path / "pending.json").exists()
    assert summary(writer, 2)["generation_seconds_per_correct"] == 2.5
    with pytest.raises(ValueError, match="same sample"):
        writer.commit(record, tokens)
    writer.close()
    resumed = RunWriter(tmp_path, config)
    assert len(resumed.records) == 1
    assert summary(resumed, 1)["complete"]
    resumed.close()
    with pytest.raises(ValueError, match="Incompatible resume"):
        RunWriter(tmp_path, {"experiment": {"seed": 1}})


@pytest.mark.parametrize("crash_after", ["journal", "tokens", "record"])
def test_preemption_recovery_preserves_exactly_one_pair_and_original_timing(tmp_path, crash_after):
    record, tokens = pair(tmp_path)
    config = {"experiment": {"seed": 0}}
    writer = RunWriter(tmp_path, config)
    journal = dict(record=asdict(record), tokens=tokens)
    (tmp_path / "pending.json").write_text(json.dumps(journal))
    if crash_after in {"tokens", "record"}:
        writer._append("tokens.jsonl", tokens)
    if crash_after == "record":
        writer._append("records.jsonl", asdict(record))
    else:
        with (tmp_path / "records.jsonl").open("ab") as stream:
            stream.write(b'{"partially_written":')
    writer.close()
    resumed = RunWriter(tmp_path, config)
    assert len(resumed.records) == len(resumed.tokens) == 1
    assert list(resumed.records.values())[0]["wall_time_s"] == 2.5
    assert len(read_complete_rows(tmp_path / "tokens.jsonl")) == 1
    assert len(read_complete_rows(tmp_path / "records.jsonl")) == 1
    assert not (tmp_path / "pending.json").exists()
    resumed.close()


def test_conflicting_resume_and_concurrent_writer_are_rejected(tmp_path):
    writer = RunWriter(tmp_path, {"experiment": {}})
    with pytest.raises(BlockingIOError):
        RunWriter(tmp_path, {"experiment": {}})
    record, tokens = pair(tmp_path)
    writer.commit(record, tokens)
    writer.close()
    (tmp_path / "tokens.jsonl").write_text("")
    with pytest.raises(ValueError, match="mismatch"):
        RunWriter(tmp_path, {"experiment": {}})


def test_corruption_in_complete_rows_is_not_silently_truncated(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"bad":}\n')
    with pytest.raises(json.JSONDecodeError):
        read_complete_rows(path)


def test_pilot_has_fixed_dev_membership_and_aime_first(monkeypatch):
    from qspec import generation
    math = [Problem(f"math500:{i:03d}", "q", "1", {"dataset": "math500", "level": i % 5 + 1}) for i in range(500)]
    a24 = [Problem(f"a24:{i}", "q", "1", {"dataset": "aime2024"}) for i in range(30)]
    a25 = [Problem(f"a25:{i}", "q", "1", {"dataset": "aime2025-i" if i < 15 else "aime2025-ii"}) for i in range(30)]
    monkeypatch.setattr(generation, "load_benchmark", lambda name, **kw: {"math500": math, "aime2024": a24, "aime2025": a25}[name])
    pilot = select_problems("pilot", seed=17)
    assert pilot == select_problems("pilot", seed=17)
    assert len(pilot) == len({p.problem_id for p in pilot}) == 30
    assert sum(p.meta["dataset"] == "aime2024" for p in pilot[:10]) == 5
    assert all(p.meta["dataset"] != "math500" for p in pilot[:10])
    assert all(p.meta["dataset"] == "math500" for p in pilot[10:])
    from qspec.data import math_development_split
    dev, _ = math_development_split(math)
    assert {p.problem_id for p in pilot[10:]} <= {p.problem_id for p in dev}
    assert select_problems("pilot", seed=17, limit=3) == pilot[:3]
    with pytest.raises(ValueError):
        select_problems("pilot", seed=17, limit=31)


@pytest.mark.parametrize("backend", ["hf", "vllm"])
def test_canned_cli_streaming_and_complete_resume_never_loads_model_again(tmp_path, monkeypatch, backend):
    from qspec import generation, generation_backends
    home = tmp_path / "hf"
    model = "Qwen/Qwen3-0.6B"
    (home / "hub/models--Qwen--Qwen3-0.6B/snapshots/abc").mkdir(parents=True)
    for key in ["HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TOKENIZERS_PARALLELISM"]:
        monkeypatch.setenv(key, "1")
    monkeypatch.setattr(generation, "read_manifest", lambda *a: {"models": {model: {"revision": "abc"}}})
    problem = Problem("math500:1", "q", "42", {"dataset": "math500"})
    monkeypatch.setattr(generation, "select_problems", lambda *a, **kw: [problem])
    monkeypatch.setattr(generation, "load_tokenizer", lambda *a, **kw: CannedTokenizer())
    monkeypatch.setattr(generation, "format_prompt", lambda *a, **kw: [1, 2])
    monkeypatch.setattr(generation, "_code_hash", lambda: "unchanged")
    monkeypatch.setattr(generation.importlib.metadata, "version", lambda *a: "test")
    monkeypatch.setattr(generation.subprocess, "check_output", lambda *a, **kw: "commit\n")
    loads, seeds, smoke_calls = [], [], []
    def smoke(command, check):
        smoke_calls.append(command)
        if len(smoke_calls) == 1:
            raise generation.subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(generation.subprocess, "run", smoke)
    class CannedBackend:
        def __init__(self, *a):
            loads.append(True)
        def generate(self, prompt_ids, seed):
            seeds.append(seed)
            return Generated([10, 11, 12, 13, 14], "stop", 2.5)
        def generate_batch(self, prompts, chunk_seeds):
            return [self.generate(ids, seed) for ids, seed in zip(prompts, chunk_seeds)]
    monkeypatch.setattr(generation_backends, "HFBackend", CannedBackend)
    monkeypatch.setattr(generation_backends, "VLLMBackend", CannedBackend)
    out = tmp_path / "run"
    argv = ["--model", model, "--cache-dir", str(home), "--out", str(out),
            "--n-samples", "2", "--max-new-tokens", "5", "--smoke-first"]
    with pytest.raises(generation.subprocess.CalledProcessError):
        generation.main(backend, argv)
    assert not loads and not (out / "DONE").exists()
    generation.main(backend, argv)
    assert len(loads) == 1 and len(seeds) == 2 and seeds[0] != seeds[1]
    assert len(smoke_calls) == 2 and "Qwen/Qwen3-0.6B" in smoke_calls[-1]
    assert json.loads((out / "summary.json").read_text())["complete"]
    assert len(read_complete_rows(out / "tokens.jsonl")) == 2
    assert len(read_complete_rows(out / "records.jsonl")) == 2
    (out / "DONE").unlink()  # preemption after the final pair but before the marker
    generation.main(backend, argv)
    assert (out / "DONE").exists() and len(loads) == 1
    assert len(smoke_calls) == 2
    assert len(read_complete_rows(out / "records.jsonl")) == 2
    with pytest.raises(ValueError, match="Incompatible resume"):
        generation.main(backend, argv + ["--seed", "123"])


def test_vllm_chunk_keeps_request_seeds_and_amortizes_elapsed_once(monkeypatch):
    import sys
    from qspec import generation_backends
    seen = []
    def generate(prompts, sampling, use_tqdm):
        seen.append((prompts, [s.seed for s in sampling]))
        return [SimpleNamespace(finished=True, outputs=[SimpleNamespace(token_ids=[i], finish_reason="stop")])
                for i in range(len(prompts))]
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None)))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **kw: SimpleNamespace(**kw)))
    ticks = iter([1.0, 7.0])
    monkeypatch.setattr(generation_backends.time, "perf_counter", lambda: next(ticks))
    runner = generation_backends.VLLMBackend.__new__(generation_backends.VLLMBackend)
    runner.llm = SimpleNamespace(generate=generate)
    runner.args = SimpleNamespace(temperature=.6, top_p=.95, top_k=20, max_new_tokens=16)
    outputs = runner.generate_batch([[1, 2], [3, 4]], [123, 456])
    assert len(seen) == 1 and seen[0][1] == [123, 456]
    assert [x.token_ids for x in outputs] == [[0], [1]]
    assert [x.wall_time_s for x in outputs] == [3.0, 3.0]
    assert sum(x.wall_time_s for x in outputs) == 6.0


def test_hf_dense_export_load_uses_original_unquantized_config(monkeypatch):
    import sys
    from qspec.generation_backends import HFBackend
    original = SimpleNamespace(max_position_embeddings=40960)
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[9, 10]))
    model.eval = lambda: model
    seen = {}
    def load(path, **kwargs):
        seen.update(kwargs)
        return model
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        bfloat16="bfloat16", cuda=SimpleNamespace(is_available=lambda: True)))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **kw: original),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=load)))
    runner = HFBackend("dense", "base", SimpleNamespace(pad_token_id=None),
                       SimpleNamespace(device="cuda"), 16384)
    assert seen["config"] is original and seen["local_files_only"]
    assert seen["torch_dtype"] == "bfloat16" and seen["device_map"] == {"": "cuda"}
    assert runner.eos_ids == {9, 10}
