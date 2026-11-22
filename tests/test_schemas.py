from qspec.schemas import (Provenance, GenerationRecord, OverlapRecord, RoundRecord, TimingRecord,
                           to_json, from_json, write_jsonl, read_jsonl)


def _prov():
    return Provenance(model_id="Qwen/Qwen3-1.7B", model_revision="abc", quant_config="bf16",
                      engine="hf", engine_version="4.57.6", code_commit="deadbeef", seed=0,
                      sampling={"temperature": 0.6, "top_p": 0.95, "top_k": 20})


def test_roundtrip_all(tmp_path):
    recs = [
        GenerationRecord(_prov(), "math500/1", "math500", 0, "bf16", 50, 1000, 30, 1030, True, False,
                         "42", True, 12.5),
        OverlapRecord(_prov(), "math500/1", "combined", 8, 0.05, "gptq-w4g128", 50,
                      [0.9, 0.8], [1.2, 0.3], [11, 12], [51, 52]),
        RoundRecord(_prov(), "math500/1", "sparse", 8, 0.05, "bf16", 0, 51, 8, 5, True, False, 6,
                    "none", 123, 2.1),
        TimingRecord(_prov(), "vllm", "Qwen/Qwen3-1.7B", "bf16", "dense", 1, 4096, 8, "target",
                     5.0, 4.9, 5.2, 20, "A100-40GB", 6.1),
    ]
    for r in recs:
        assert from_json(type(r), to_json(r)) == r
    p = tmp_path / "x.jsonl"
    write_jsonl(p, recs[:1])
    write_jsonl(p, recs[:1])
    assert list(read_jsonl(p, GenerationRecord)) == [recs[0], recs[0]]
