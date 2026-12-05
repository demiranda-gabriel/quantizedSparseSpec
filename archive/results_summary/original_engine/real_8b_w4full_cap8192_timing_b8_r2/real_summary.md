# Real-prompt aligned inference

Separate-v2 real inference; unchanged full-vocab sampler/RNG and k+2 phase schedule. Support recording, q sentinels, full probability scans and full KV-prefix scans disabled; cheap bounds/ownership and live-row compaction retained.

| B | Arm | Status | Output tok/s | Scored tok/s | E[R] | Accuracy | vs full |
|---|---|---|---|---|---|---|---|
| 8 | bf16_full | measured | 416.4160689864717 | 383.32962364378665 | None | {'correct': 37, 'total': 60, 'by_dataset': {'aime2024': {'correct': 4, 'total': 10, 'truncated': 6, 'eos_finished': 4}, 'aime2025-i': {'correct': 0, 'total': 4, 'truncated': 4, 'eos_finished': 0}, 'aime2025-ii': {'correct': 0, 'total': 6, 'truncated': 6, 'eos_finished': 0}, 'math500': {'correct': 33, 'total': 40, 'truncated': 7, 'eos_finished': 33}}, 'fraction': 0.6166666666666667, 'cap': 8192, 'truncated': 23, 'eos_finished': 37, 'scope': 'Accuracy under the declared output cap; truncation-limited, report truncation counts'} | 1.0 |
| 8 | w4_full | measured | 522.319081743998 | 470.3398559177097 | 4.728208904771103 | {'correct': 35, 'total': 60, 'by_dataset': {'aime2024': {'correct': 3, 'total': 10, 'truncated': 7, 'eos_finished': 3}, 'aime2025-i': {'correct': 0, 'total': 4, 'truncated': 4, 'eos_finished': 0}, 'aime2025-ii': {'correct': 0, 'total': 6, 'truncated': 6, 'eos_finished': 0}, 'math500': {'correct': 32, 'total': 40, 'truncated': 8, 'eos_finished': 32}}, 'fraction': 0.5833333333333334, 'cap': 8192, 'truncated': 25, 'eos_finished': 35, 'scope': 'Accuracy under the declared output cap; truncation-limited, report truncation counts'} | 1.2543201875357188 |

Seeded replay parity required against instrumented engine before timing use; tracing and q sentinel DISABLED. Existing HF teacher gate FAIL remains unresolved; no HF-equivalence or target-law certification from timing/parity.
Diagnostic output cap: 8192
