import pytest

from qspec.grade import answers_equivalent, extract_answer, grade_answer


# Independent hand labels. Fraction/equation/set semantics are checked by the
# installed verifier; extraction and incorrect labels prevent permissive grading.
CASES = [
    ("42", r"\boxed{42}", True),
    ("42", r"\boxed{41}", False),
    ("0", r"\boxed{0}", True),
    ("7", r"\boxed{007}", True),
    ("007", r"\boxed{7}", True),
    ("-5", r"\boxed{-5}", True),
    ("5", r"\boxed{-5}", False),
    (r"\frac{1}{2}", r"\boxed{0.5}", True),
    (r"\frac{2}{4}", r"\boxed{\frac{1}{2}}", True),
    (r"\dfrac{3}{4}", r"\boxed{\frac{3}{4}}", True),
    (r"\frac{1}{3}", r"\boxed{\frac{2}{3}}", False),
    (r"\sqrt{4}", r"\boxed{2}", True),
    (r"\sqrt{2}", r"\boxed{\sqrt{2}}", True),
    (r"\sqrt{2}", r"\boxed{2}", False),
    ("x+1", r"\boxed{1+x}", True),
    ("x+1", r"\boxed{x+2}", False),
    ("(x+1)^2", r"\boxed{x^2+2x+1}", True),
    (r"\pi", r"\boxed{\pi}", True),
    (r"\pi", r"\boxed{3}", False),
    ("(0,1)", r"\boxed{(0,1)}", True),
    ("[0,1]", r"\boxed{[0,1]}", True),
    ("(0,1)", r"\boxed{[0,1]}", False),
    (r"\{1,2\}", r"\boxed{\{2,1\}}", True),
    (r"\{1,2\}", r"\boxed{\{1,3\}}", False),
    (r"\text{Evelyn}", r"\boxed{\text{Evelyn}}", True),
    (r"\text{Evelyn}", r"\boxed{Evelyn}", True),
    (r"\text{Evelyn}", r"\boxed{Evelny}", False),
    (r"\text{Alice}", r"\boxed{Celia}", False),
    ("2", r"\boxed{2\text{ cm}}", True),
    ("2", r"\boxed{3\text{ cm}}", False),
    ("42", r"earlier \boxed{7}, finally \boxed{42}", True),
    ("42", r"earlier \boxed{42}, finally \boxed{7}", False),
    ("42", r"<think>\boxed{7}</think>\boxed{42}", True),
    ("42", r"<think>\boxed{42}</think>\boxed{7}", False),
    ("42", r"<think>\boxed{42}</think>Final answer: 7", False),
    ("42", "Final answer: 42", True),
    ("42", "The answer is 42.", True),
    ("42", "42", True),
    (r"\frac{1}{2}", r"Final answer: $\frac{1}{2}$", True),
    ("42", "Working: 42\nNo final answer.", False),
    ("42", "", False),
    ("42", r"\boxed{}", False),
    ("42", r"\boxed{42", False),
    ("42", r"\boxed{42} then \boxed{7", False),
    ("42", r"<think>\boxed{42}</think>", False),
    ("42", r"\boxed{\frac{84}{2}}", True),
    (r"\frac{1}{2}", r"\boxed { \frac{1}{2} }", True),
    ("1", r"\boxed{10}", False),
    ("10", r"\boxed{1}", False),
    ("x", r"\boxed{y}", False),
]


@pytest.mark.parametrize("gold,output,expected", CASES)
def test_hand_labeled_grading(gold, output, expected):
    assert grade_answer(gold, output).correct is expected


@pytest.mark.parametrize("gold,output,expected", [case for case in CASES if case[2]])
def test_truncation_always_overrides_an_apparently_correct_answer(gold, output, expected):
    result = grade_answer(gold, output, truncated=True)
    assert result.correct is False and result.method == "truncated"


def test_nested_and_escaped_braces_and_last_answer():
    assert extract_answer(r"\boxed{\frac{1}{\sqrt{2}}}") == r"\frac{1}{\sqrt{2}}"
    assert extract_answer(r"\boxed{\{1,2\}}") == r"\{1,2\}"
    assert extract_answer(r"\boxed{1} \boxed{2}") == "2"
    assert extract_answer("reason\n</think>\nFinal answer: 42") == "42"


def test_strict_fallback_does_not_remove_meaningful_word_spaces():
    assert answers_equivalent(r"\text{Evelyn}", "Evelyn")
    assert not answers_equivalent(r"\text{Ann Lee}", "AnnLee")
    assert not answers_equivalent("", "")
