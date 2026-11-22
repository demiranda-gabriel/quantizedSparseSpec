"""Run bookkeeping shared by the B3 scripts (Codex B3 review fixes).

- frozen run config: <out>/run_config.json; a rerun with different settings into the same directory is refused
- atomic per-observation artifacts: <out>/<kind>/<id>.json written via tmp + fsync + rename
- tolerant JSONL reading: an incomplete final line (live/interrupted stream) is ignored and reported
- manifest-pinned model revisions
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

FP = Path(__file__).resolve().parents[2]


def manifest_revision(model: str) -> str:
    m = json.loads((FP / "hf_cache" / "qspec_manifest.json").read_text())
    return m["models"][model]["revision"]


def freeze_config(out: Path, cfg: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    p = out / "run_config.json"
    if p.exists():
        old = json.loads(p.read_text())
        if old != cfg:
            diff = {k: (old.get(k), cfg.get(k)) for k in set(old) | set(cfg) if old.get(k) != cfg.get(k)}
            raise SystemExit(f"refusing to resume {out}: run config differs: {diff}")
    else:
        atomic_write_json(p, cfg)


def atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)


def obs_id(*parts) -> str:
    key = "|".join(str(p) for p in parts)
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def read_jsonl_tolerant(path: Path) -> tuple[list, dict]:
    """Newline-terminated JSON lines only (A1 commit convention): an unterminated final line is ignored even if it
    parses, and reported as incomplete_tail."""
    rows, info = [], {"incomplete_tail": False}
    text = Path(path).read_text()
    lines = text.split("\n")
    complete, tail = lines[:-1], lines[-1]
    for l in complete:
        if l.strip():
            rows.append(json.loads(l))          # a corrupt terminated line is a real error
    if tail.strip():
        info["incomplete_tail"] = True
    return rows, info


def trace_hash(trace: dict) -> str:
    h = hashlib.sha1(json.dumps([trace["prompt_token_ids"], trace["output_token_ids"]]).encode())
    return h.hexdigest()[:16]


def file_fingerprint(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]
