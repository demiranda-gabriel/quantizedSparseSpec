# Real-prompt aligned inference

Separate-v2 real inference; unchanged full-vocab sampler/RNG and k+2 phase schedule. Support recording, q sentinels, full probability scans and full KV-prefix scans disabled; cheap bounds/ownership and live-row compaction retained.

| B | Arm | Status | Output tok/s | Scored tok/s | E[R] | Accuracy | vs full |
|---|---|---|---|---|---|---|---|
| 8 | bf16_sparse | measured | 397.7768984788279 | 371.5413587912945 | 4.546019800386349 | {'correct': 24, 'total': 60, 'by_dataset': {'aime2024': {'correct': 0, 'total': 10, 'truncated': 10, 'eos_finished': 0}, 'aime2025-i': {'correct': 0, 'total': 4, 'truncated': 4, 'eos_finished': 0}, 'aime2025-ii': {'correct': 0, 'total': 6, 'truncated': 6, 'eos_finished': 0}, 'math500': {'correct': 24, 'total': 40, 'truncated': 16, 'eos_finished': 24}}, 'fraction': 0.4, 'cap': 4096, 'truncated': 36, 'eos_finished': 24, 'scope': 'Accuracy under the declared output cap; truncation-limited, report truncation counts'} | None |
| 8 | w4_sparse | measured | 562.8959165789345 | 517.8431466919164 | 4.464129433440811 | {'correct': 23, 'total': 60, 'by_dataset': {'aime2024': {'correct': 0, 'total': 10, 'truncated': 10, 'eos_finished': 0}, 'aime2025-i': {'correct': 0, 'total': 4, 'truncated': 4, 'eos_finished': 0}, 'aime2025-ii': {'correct': 0, 'total': 6, 'truncated': 6, 'eos_finished': 0}, 'math500': {'correct': 23, 'total': 40, 'truncated': 17, 'eos_finished': 23}}, 'fraction': 0.38333333333333336, 'cap': 4096, 'truncated': 37, 'eos_finished': 23, 'scope': 'Accuracy under the declared output cap; truncation-limited, report truncation counts'} | None |

Seeded replay parity required against instrumented engine before timing use; tracing and q sentinel DISABLED. Existing HF teacher gate FAIL remains unresolved; no HF-equivalence or target-law certification from timing/parity.
Diagnostic output cap: 4096
