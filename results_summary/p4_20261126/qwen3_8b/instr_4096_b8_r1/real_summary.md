# Real-prompt aligned inference

Separate-v2 real inference; unchanged full-vocab sampler/RNG and k+2 phase schedule. Full original instrumentation retained.

| B | Arm | Status | Output tok/s | Scored tok/s | E[R] | Accuracy | vs full |
|---|---|---|---|---|---|---|---|
| 8 | bf16_full | measured | 486.6691821332195 | 452.07240888379414 | None | {'correct': 24, 'total': 60, 'by_dataset': {'aime2024': {'correct': 1, 'total': 10, 'truncated': 9, 'eos_finished': 1}, 'aime2025-i': {'correct': 0, 'total': 4, 'truncated': 4, 'eos_finished': 0}, 'aime2025-ii': {'correct': 0, 'total': 6, 'truncated': 6, 'eos_finished': 0}, 'math500': {'correct': 23, 'total': 40, 'truncated': 17, 'eos_finished': 23}}, 'fraction': 0.4, 'cap': 4096, 'truncated': 36, 'eos_finished': 24, 'scope': 'Accuracy under the declared output cap; truncation-limited, report truncation counts'} | 1.0 |
| 8 | w4_sparse | measured | 584.0516396493738 | 542.0649869701481 | 4.376769311850625 | {'correct': 22, 'total': 60, 'by_dataset': {'aime2024': {'correct': 0, 'total': 10, 'truncated': 10, 'eos_finished': 0}, 'aime2025-i': {'correct': 0, 'total': 4, 'truncated': 4, 'eos_finished': 0}, 'aime2025-ii': {'correct': 0, 'total': 6, 'truncated': 6, 'eos_finished': 0}, 'math500': {'correct': 22, 'total': 40, 'truncated': 18, 'eos_finished': 22}}, 'fraction': 0.36666666666666664, 'cap': 4096, 'truncated': 38, 'eos_finished': 22, 'scope': 'Accuracy under the declared output cap; truncation-limited, report truncation counts'} | 1.200099905831919 |
| 8 | w4_full | measured | 610.4578142022136 | 557.8209210671655 | 4.71467044366422 | {'correct': 22, 'total': 60, 'by_dataset': {'aime2024': {'correct': 0, 'total': 10, 'truncated': 10, 'eos_finished': 0}, 'aime2025-i': {'correct': 0, 'total': 4, 'truncated': 4, 'eos_finished': 0}, 'aime2025-ii': {'correct': 0, 'total': 6, 'truncated': 6, 'eos_finished': 0}, 'math500': {'correct': 22, 'total': 40, 'truncated': 18, 'eos_finished': 22}}, 'fraction': 0.36666666666666664, 'cap': 4096, 'truncated': 38, 'eos_finished': 22, 'scope': 'Accuracy under the declared output cap; truncation-limited, report truncation counts'} | 1.2543588881596957 |

Instrumented actual-q and full target supports; independent preservation gate required. Existing HF teacher gate FAIL remains unresolved; no HF-equivalence or target-law certification from timing/parity.
Diagnostic output cap: 4096
