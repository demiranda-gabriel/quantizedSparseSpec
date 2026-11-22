"""CPU-safe D2 plans, native round accounting, and strict token comparison."""
from __future__ import annotations
import hashlib
import json
import statistics
from pathlib import Path

MODEL = "Qwen/Qwen3-1.7B"

def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def round_accounting(*, proposed, output, prefix_length, prompt_length, cap, eos_ids,
                     after_terminal=False):
    """Keep native verifier work separate from EOS/cap-clipped semantic output.

    Native output includes one correction/bonus. Native Pillar reserves
    len(output)+1 recent positions, including its extra scheduler position.
    """
    if not 1 <= len(output) <= proposed + 1:
        raise ValueError("Invalid native verifier output")
    remaining = max(0, cap - (prefix_length - prompt_length))
    canonical = []
    reason = "none"
    if after_terminal:
        reason = "post_terminal"
    else:
        for token in output[:remaining]:
            canonical.append(token)
            if token in eos_ids:
                reason = "eos"
                break
        if reason == "none" and len(canonical) >= remaining:
            reason = "cap"
    accepted = len(output) - 1
    return dict(n_proposed=proposed, native_output_token_ids=list(output),
                native_n_accepted=accepted, native_n_appended=len(output),
                native_recent_count=len(output) + 1,
                canonical_output_token_ids=canonical, n_appended=len(canonical),
                n_accepted=min(accepted, len(canonical)),
                appended_bonus=bool(canonical and len(canonical) == len(output)
                                    and accepted == proposed),
                appended_correction=bool(canonical and len(canonical) == len(output)
                                         and accepted < proposed),
                context_len=prefix_length, terminal_reason=reason)


def acceptance(rows, k):
    def stats(items):
        n = len(items)
        proposed = sum(x["n_proposed"] for x in items)
        return dict(rounds=n, n_proposed=proposed,
                    native_acceptance=sum(x["native_n_accepted"] for x in items)/proposed if proposed else None,
                    native_E_R=sum(x["native_n_appended"] for x in items)/n if n else None,
                    E_R=sum(x["n_appended"] for x in items)/n if n else None)
    return dict(all_native_rounds=stats(rows),
                # Terminal clipping and staggered first rounds differ from fixed-k HF.
                steady_nonterminal_full_k=stats([x for x in rows if x["n_proposed"] == k
                                                 and x["terminal_reason"] == "none"]))


def compare_tokens(full, sparse, eos_ids):
    """No special-token stripping in the strict gate. EOS-only is diagnostic."""
    if set(full) != set(sparse):
        raise ValueError("Different problem sets in greedy comparison")
    def content(tokens):
        for i, token in enumerate(tokens):
            if token in eos_ids:
                return tokens[:i]
        return tokens
    mismatches = []
    for problem_id in sorted(full):
        a, b = full[problem_id], sparse[problem_id]
        if a != b:
            at = next((i for i, (x,y) in enumerate(zip(a,b)) if x != y), min(len(a),len(b)))
            mismatches.append(dict(problem_id=problem_id, first_mismatch=at,
                                   full_length=len(a), sparse_length=len(b),
                                   full_token=a[at] if at < len(a) else None,
                                   sparse_token=b[at] if at < len(b) else None,
                                   eos_only_diagnostic=content(a) == content(b)))
    return dict(gate="PASS" if not mismatches else "FAIL", problems=len(full),
                exact_matches=len(full)-len(mismatches), mismatches=mismatches,
                tie_policy="No tie exemptions; every raw-token mismatch fails the gate")


def summarize_records(rows):
    out = {}
    for dataset in sorted({r["dataset"] for r in rows}):
        selected = [r for r in rows if r["dataset"] == dataset]
        out[dataset] = dict(n=len(selected), accuracy=statistics.mean(r["correct"] for r in selected),
                            mean_capped_length=statistics.mean(r["total_tokens"] for r in selected),
                            median_capped_length=statistics.median(r["total_tokens"] for r in selected),
                            truncation_rate=statistics.mean(r["truncated"] for r in selected))
    return out


def validate_gate(path: Path):
    if not (path / "DONE").is_file():
        raise RuntimeError("D1 has not passed: missing DONE")
    gate = json.loads((path / "kernel_gate.json").read_text())
    if gate.get("gate") != "PASS" or gate.get("capability") != [8,0]:
        raise RuntimeError("D1 has not passed the A100 kernel gate")
    return gate
