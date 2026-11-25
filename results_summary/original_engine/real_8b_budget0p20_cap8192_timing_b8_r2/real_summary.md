# Real-prompt aligned inference

Separate-v2 real inference; unchanged full-vocab sampler/RNG and k+2 phase schedule. Support recording, q sentinels, full probability scans and full KV-prefix scans disabled; cheap bounds/ownership and live-row compaction retained.

| B | Arm | Status | Output tok/s | Scored tok/s | E[R] | Accuracy | vs full |
|---|---|---|---|---|---|---|---|
| 8 | bf16_sparse | measured | 400.15427206989483 | 364.95907259134344 | 4.740874136084883 | {'correct': 36, 'total': 60, 'by_dataset': {'aime2024': {'correct': 5, 'total': 10, 'truncated': 5, 'eos_finished': 5}, 'aime2025-i': {'correct': 0, 'total': 4, 'truncated': 4, 'eos_finished': 0}, 'aime2025-ii': {'correct': 0, 'total': 6, 'truncated': 6, 'eos_finished': 0}, 'math500': {'correct': 31, 'total': 40, 'truncated': 9, 'eos_finished': 31}}, 'fraction': 0.6, 'cap': 8192, 'truncated': 24, 'eos_finished': 36, 'scope': 'Accuracy under the declared output cap; truncation-limited, report truncation counts'} | None |
| 8 | w4_sparse | measured | 549.7310632414235 | 494.7501945064056 | 4.607611105755327 | {'correct': 37, 'total': 60, 'by_dataset': {'aime2024': {'correct': 5, 'total': 10, 'truncated': 5, 'eos_finished': 5}, 'aime2025-i': {'correct': 0, 'total': 4, 'truncated': 4, 'eos_finished': 0}, 'aime2025-ii': {'correct': 0, 'total': 6, 'truncated': 6, 'eos_finished': 0}, 'math500': {'correct': 32, 'total': 40, 'truncated': 8, 'eos_finished': 32}}, 'fraction': 0.6166666666666667, 'cap': 8192, 'truncated': 23, 'eos_finished': 37, 'scope': 'Accuracy under the declared output cap; truncation-limited, report truncation counts'} | None |

Seeded replay parity required against instrumented engine before timing use; tracing and q sentinel DISABLED. Existing HF teacher gate FAIL remains unresolved; no HF-equivalence or target-law certification from timing/parity.
Diagnostic output cap: 8192
