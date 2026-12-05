"""A3 CPU analysis of GenerationRecords, with problem-cluster bootstrap CIs."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qspec_archive.inflation import LENGTH_FIELDS, analyze, markdown, read_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="Run directories or records.jsonl files")
    parser.add_argument("--out", type=Path, default=Path("results/A/summary"))
    parser.add_argument("--length-field", choices=LENGTH_FIELDS, default="total_tokens")
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--allow-missing", action="store_true", help="Report queued/missing inputs explicitly")
    args = parser.parse_args()
    records, audit = read_runs(args.runs, allow_missing=args.allow_missing)
    result = analyze(records, length_field=args.length_field, n_bootstrap=args.bootstrap_replicates, seed=args.seed)
    result["inputs"] = audit
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in [("inflation.json", json.dumps(result, indent=2, allow_nan=False) + "\n"),
                       ("inflation.md", markdown(result))]:
        path = args.out / name
        temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
        temporary.write_text(text)
        temporary.replace(path)
    print(json.dumps(dict(data_status=result["data_status"], samples=len(records),
                          protocol_groups=len(result["groups"]), out=str(args.out))), flush=True)


if __name__ == "__main__":
    main()
