"""T0.3 real-gold self-check, using only T0.2's prepared offline cache."""

import argparse
import json
from pathlib import Path

from qspec.data import DATASETS, load_benchmark
from qspec.grade import answers_equivalent, grade_answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args()
    counts, failures = {}, []
    for name in DATASETS:
        problems = load_benchmark(name, cache_dir=args.cache_dir)
        counts[name] = len(problems)
        for problem in problems:
            gold = problem.gold_answer
            if not answers_equivalent(gold, gold) or not grade_answer(gold, f"\\boxed{{{gold}}}").correct:
                failures.append(problem.problem_id)
    report = {"gate": "FAIL" if failures else "PASS", "counts": counts,
              "n_gold_answers": sum(counts.values()), "failures": failures,
              "reviewer_adversarial_cases": "pending independent Claude review"}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "gold_selfcheck.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
