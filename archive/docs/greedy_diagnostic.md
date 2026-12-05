# D2 greedy divergence diagnostic

Run the CPU planner with `code/envs/hf/.venv/bin/python code/scripts/diagnose_native_greedy.py --dry-run`
from final_project. Submit `code/scripts/hqsub.sh D2_greedy_diag hf 3 -- code/scripts/diagnose_native_greedy.py`
through Claude. The controller uses the D1 SparseSpec environment inside allocated GPU workers;
resume with the same command and output path. Source hashes freeze the diagnostic while it runs.

The six original greedy units retain batch composition, seed, warmup, cap, attention/cache and sampler
settings. Execution stops after collecting the requested first divergences. Only actual dense target
emissions count: verification logits after the first rejected proposal are discarded. Prefix and emitted
token reproduction are checked before comparisons. Raw vectors and top logits, margins, ties, actual
argmax and emitted IDs are retained. No upstream sources or D2 worker sources are edited.

Three full-mode single-request controls force the original full-mode integer prefix before the probe;
this calibrates batch effects at an identical prefix. They are labelled teacher-forced controls, not
free-running parity checks. One original full unit is repeated to check same-configuration reproducibility.

The original strict parity failure remains FAIL. A margin within two actual top-logit ULPs is only a
triage label. BF16 logits around 32 have ULP .25, so a universal .01 threshold is inappropriate. Neither
near margins nor matching the full-mode batching noise proves cache correctness. Results that fail to
reproduce prefixes/emissions are unresolved. A native emission differing from its captured dense argmax
requires sampler/verification investigation even if the two largest logits are close.
