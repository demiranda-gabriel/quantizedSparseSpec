"""Final-answer extraction and conservative Math-Verify equivalence (T0.3)."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class GradeResult:
    extracted_answer: str | None
    correct: bool
    method: str


def _escaped(text: str, index: int) -> bool:
    backslashes = 0
    while index > 0 and text[index - 1] == "\\":
        backslashes += 1
        index -= 1
    return backslashes % 2 == 1


def _candidate(text: str) -> tuple[str | None, bool]:
    # Reasoning boxes cannot override a final response after </think>.
    section = text.rsplit("</think>", 1)[-1].strip()
    matches = list(re.finditer(r"\\boxed\s*\{", section))
    if matches:
        start = matches[-1].end()
        depth = 1
        for index in range(start, len(section)):
            if _escaped(section, index):
                continue
            if section[index] == "{":
                depth += 1
            elif section[index] == "}":
                depth -= 1
                if depth == 0:
                    return section[start:index].strip() or None, True
        # Never credit an earlier answer when the final box is malformed.
        return None, True
    lines = [line.strip() for line in section.splitlines() if line.strip()]
    if not lines:
        return None, False
    last = re.sub(r"^(?:final\s+answer(?:\s+is)?|answer(?:\s+is)?)\s*[:=]?\s*",
                  "", lines[-1], flags=re.IGNORECASE).strip()
    # Bare answers need a LaTeX envelope; prose and already-delimited math
    # instead use Math-Verify's explicit expression/LaTeX extraction targets.
    clean = not re.search(r"[A-Za-z]{2,}", re.sub(r"\\[A-Za-z]+", "", last)) and "$" not in last
    return last or None, clean


def extract_answer(text: str) -> str | None:
    """Last balanced box in the answer section, otherwise its last nonempty line.

    If no closing thinking tag exists, the entire output is the answer section.
    Missing-box fallback is heuristic and deliberately does not search earlier
    reasoning lines for a matching intermediate value.
    """
    return _candidate(text)[0]


def _strict_normalize(value: str) -> str:
    value = value.strip()
    for left, right in [("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")]:
        if value.startswith(left) and value.endswith(right) and len(value) > len(left) + len(right):
            value = value[len(left):-len(right)].strip()
            break
    match = re.fullmatch(r"\\text\{([^{}]*)\}", value)
    if match:
        value = match[1]
    return " ".join(value.split())


def _literal_text(value: str) -> bool:
    # Avoid treating a person's name as an unordered product of variables.
    return bool(re.fullmatch(r"[A-Za-z]{2,}(?:[ -][A-Za-z]+)*", _strict_normalize(value)))


def answers_equivalent(gold: str, prediction: str, *, clean_prediction: bool = True) -> bool:
    """Call Math-Verify in gold/prediction order; string fallback is exact only."""
    normalized_gold, normalized_pred = _strict_normalize(gold), _strict_normalize(prediction)
    if not normalized_gold or not normalized_pred:
        return False
    if _literal_text(gold) or _literal_text(prediction):
        return normalized_gold == normalized_pred
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    configs = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]
    try:
        parsed_gold = parse(f"${normalized_gold}$", extraction_config=configs,
                            fallback_mode="no_fallback", extraction_mode="first_match")
        pred_text = f"${normalized_pred}$" if clean_prediction else prediction
        parsed_pred = parse(pred_text, extraction_config=configs,
                            fallback_mode="no_fallback", extraction_mode="first_match")
        if parsed_gold and parsed_pred and verify(parsed_gold, parsed_pred):
            return True
    except (ValueError, TypeError, ArithmeticError, TimeoutError):
        # Parser failures can fall back only to strict equality, never substring
        # matching or a floating-point guess. Installation errors remain visible.
        pass
    return normalized_gold == normalized_pred


def grade_answer(gold: str, output: str, *, truncated: bool = False) -> GradeResult:
    extracted, clean = _candidate(output)
    if truncated:
        return GradeResult(extracted, False, "truncated")
    if extracted is None:
        return GradeResult(None, False, "missing_answer")
    return GradeResult(extracted, answers_equivalent(gold, extracted, clean_prediction=clean),
                       "math_verify_or_strict")
