# Real-prompt aligned inference

Real-prompt end-to-end inference including all prefill/refill/sampling/support tracing; fixed scored cohort; EOS/cap inclusive; correctness pending independent target-law audit

| B | Arm | Status | Output tok/s | Scored tok/s | E[R] | Accuracy | vs full |
|---|---|---|---|---|---|---|---|
| 8 | bf16_full | measured | 684.8493587967652 | 632.5193008065584 | None | {'correct': 45, 'total': 60, 'by_dataset': {'aime2024': {'correct': 6, 'total': 10}, 'aime2025-i': {'correct': 2, 'total': 4}, 'aime2025-ii': {'correct': 1, 'total': 6}, 'math500': {'correct': 36, 'total': 40}}, 'fraction': 0.75} | 1.0 |
| 8 | bf16_sparse | measured | 577.1417165339966 | 525.6412956999777 | 6.750436554132713 | {'correct': 42, 'total': 60, 'by_dataset': {'aime2024': {'correct': 5, 'total': 10}, 'aime2025-i': {'correct': 1, 'total': 4}, 'aime2025-ii': {'correct': 1, 'total': 6}, 'math500': {'correct': 35, 'total': 40}}, 'fraction': 0.7} | 0.8427279796946825 |
| 8 | w4_sparse | measured | 597.4872291689904 | 515.96576189885 | 6.273740352094355 | {'correct': 43, 'total': 60, 'by_dataset': {'aime2024': {'correct': 5, 'total': 10}, 'aime2025-i': {'correct': 2, 'total': 4}, 'aime2025-ii': {'correct': 1, 'total': 6}, 'math500': {'correct': 35, 'total': 40}}, 'fraction': 0.7166666666666667} | 0.8724359912064981 |
| 16 | bf16_full | measured | 961.7802981696959 | 794.2252201027478 | None | {'correct': 41, 'total': 60, 'by_dataset': {'aime2024': {'correct': 4, 'total': 10}, 'aime2025-i': {'correct': 2, 'total': 4}, 'aime2025-ii': {'correct': 0, 'total': 6}, 'math500': {'correct': 35, 'total': 40}}, 'fraction': 0.6833333333333333} | 1.0 |
| 16 | bf16_sparse | measured | 915.581020832557 | 756.1731111206731 | 6.738571761416589 | {'correct': 44, 'total': 60, 'by_dataset': {'aime2024': {'correct': 5, 'total': 10}, 'aime2025-i': {'correct': 2, 'total': 4}, 'aime2025-ii': {'correct': 0, 'total': 6}, 'math500': {'correct': 37, 'total': 40}}, 'fraction': 0.7333333333333333} | 0.9519648328988877 |
| 16 | w4_sparse | measured | 919.2382046424108 | 685.5146833726906 | 6.280476863164325 | {'correct': 41, 'total': 60, 'by_dataset': {'aime2024': {'correct': 5, 'total': 10}, 'aime2025-i': {'correct': 1, 'total': 4}, 'aime2025-ii': {'correct': 0, 'total': 6}, 'math500': {'correct': 35, 'total': 40}}, 'fraction': 0.6833333333333333} | 0.9557673476902736 |
| 32 | bf16_full | infeasible_pool | None | None | None | None | None |
| 32 | bf16_sparse | infeasible_pool | None | None | None | None | None |
| 32 | w4_sparse | infeasible_pool | None | None | None | None | None |

Actual-q sentinel and per-emitted-token target support recorded; independent dense teacher-forced gate required before target-law claim
Diagnostic output cap: None
