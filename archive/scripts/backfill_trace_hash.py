"""One-time migration: add trace_hash to legacy B3 segments written before the field existed.
Only run when no job is writing to the run directory. Verifies the run's frozen parent-config fingerprint against
the current parent config first, then recomputes each segment's hash from the committed parent trace."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qspec.runio import read_jsonl_tolerant, trace_hash, file_fingerprint, obs_id, atomic_write_json

for run in sys.argv[1:]:
    run = Path(run); cfg = json.loads((run / "run_config.json").read_text())
    parent = Path(cfg["traces"])
    assert file_fingerprint(parent / "config.json") == cfg["traces_config_fingerprint"], f"{run}: parent changed"
    toks, _ = read_jsonl_tolerant(parent / "tokens.jsonl")
    by = {(t["problem_id"], t["dataset"], t.get("sample_idx", 0)): t for t in toks}
    n = 0
    for p in sorted((run / "segments").glob("*.json")):
        s = json.loads(p.read_text())
        if "trace_hash" in s:
            continue
        t = by[(s["problem_id"], s["dataset"], s["sample_idx"])]
        assert obs_id(s["problem_id"], s["dataset"], s["sample_idx"], s["prefix"], s["draft"], s["bits"]) == s["segment_id"]
        assert s["context_start"] == len(t["prompt_token_ids"]) + s["prefix"]
        s["trace_hash"] = trace_hash(t); s["trace_hash_backfilled"] = True
        atomic_write_json(p, s); n += 1
    print(run, "backfilled", n)
