from qspec.grade import grade_answer
cases = [  # (gold, output, expected_correct, note)
 ("\\frac{1}{2}", "<think>maybe \\boxed{3}</think> So the answer is \\boxed{0.5}.", True, "decimal vs fraction, box inside think ignored"),
 ("10", "<think>x</think>\\boxed{10\\%}", False, "percent sign is not the same number? (10% = 0.1)"),
 ("(-\\infty, 3]", "<think>.</think>\\boxed{(-\\infty,3]}", True, "interval spacing"),
 ("(-\\infty, 3]", "<think>.</think>\\boxed{(-\\infty,3)}", False, "interval closedness"),
 ("2\\sqrt{3}", "<think>.</think>\\boxed{\\sqrt{12}}", True, "equivalent radicals"),
 ("x^2+2x+1", "<think>.</think>\\boxed{(x+1)^2}", True, "symbolic equivalence"),
 ("5", "<think>.</think>The answer is \\boxed{5} or \\boxed{6}.", False, "last box wins (6)"),
 ("\\text{(C)}", "<think>.</think>\\boxed{C}", True, "multiple-choice letter"),
 ("3", "<think>long reasoning \\boxed{3} but never closed", False, "truncated-style: no </think>, should still extract? graded with truncated=True below"),
 ("1,2", "<think>.</think>\\boxed{2, 1}", True, "unordered solution set"),
 ("045", "<think>.</think>\\boxed{45}", True, "AIME leading zeros"),
 ("\\$18.90", "<think>.</think>\\boxed{18.90}", True, "currency symbol"),
]
for i,(g,o,exp,note) in enumerate(cases):
    trunc = (i == 8)
    r = grade_answer(g, o, truncated=trunc)
    ok = (r.correct == (exp and not trunc))
    print(("OK  " if ok else "FAIL"), repr(g), "->", r.correct, "|", note)
