# Real-prompt aligned inference

Separate-v2 real inference; unchanged full-vocab sampler/RNG and k+2 phase schedule. Support recording, q sentinels, full probability scans and full KV-prefix scans disabled; cheap bounds/ownership and live-row compaction retained.

| B | Arm | Status | Output tok/s | Scored tok/s | E[R] | Accuracy | vs full |
|---|---|---|---|---|---|---|---|
| 8 | bf16_sparse | measured | 409.13078506011044 | 379.0882925196636 | 4.706767822736031 | {'correct': 21, 'total': 60, 'by_dataset': {'aime2024': {'correct': 0, 'total': 10, 'truncated': 10, 'eos_finished': 0}, 'aime2025-i': {'correct': 0, 'total': 4, 'truncated': 4, 'eos_finished': 0}, 'aime2025-ii': {'correct': 0, 'total': 6, 'truncated': 6, 'eos_finished': 0}, 'math500': {'correct': 21, 'total': 40, 'truncated': 19, 'eos_finished': 21}}, 'fraction': 0.35, 'cap': 4096, 'truncated': 39, 'eos_finished': 21, 'scope': 'Accuracy under the declared output cap; truncation-limited, report truncation counts'} | None |
| 8 | w4_sparse | measured | 570.0028090352142 | 522.8380571243714 | 4.569958767698771 | {'correct': 22, 'total': 60, 'by_dataset': {'aime2024': {'correct': 0, 'total': 10, 'truncated': 10, 'eos_finished': 0}, 'aime2025-i': {'correct': 0, 'total': 4, 'truncated': 4, 'eos_finished': 0}, 'aime2025-ii': {'correct': 0, 'total': 6, 'truncated': 6, 'eos_finished': 0}, 'math500': {'correct': 22, 'total': 40, 'truncated': 18, 'eos_finished': 22}}, 'fraction': 0.36666666666666664, 'cap': 4096, 'truncated': 38, 'eos_finished': 22, 'scope': 'Accuracy under the declared output cap; truncation-limited, report truncation counts'} | None |

Seeded replay parity required against instrumented engine before timing use; tracing and q sentinel DISABLED. Existing HF teacher gate FAIL remains unresolved; no HF-equivalence or target-law certification from timing/parity.
Diagnostic output cap: 4096
