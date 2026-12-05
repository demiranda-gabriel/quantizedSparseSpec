| Trace | Run | Controller | Tok/s | Seconds | vs off | vs best fixed (which) | E[R] | Capped | Switches (transitional rounds) | Prefill s | Repeat token equality |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| eval_a | e3_eval_a_r1_full4 | full:4 | 1142.11 | 142.88 | 1.209 | 0.980 (full:6) | 4.720 | 118/120 | 0 (0) | 2.33 | PASS |
| eval_a | e3_eval_a_r1_full6 | full:6 | 1165.27 | 139.50 | 1.234 | 1.000 (full:6) | 6.423 | 117/120 | 0 (0) | 2.48 | PASS |
| eval_a | e3_eval_a_r1_off | off | 944.45 | 171.83 | 1.000 | 0.811 (full:6) | — | 116/120 | 0 (0) | 2.27 | PASS |
| eval_a | e3_eval_a_r1_s204 | sparse:4 | 1148.79 | 142.11 | 1.216 | 0.986 (full:6) | 4.576 | 118/120 | 1 (1) | 2.42 | FAIL |
| eval_a | e3_eval_a_r1_s206 | sparse:6 | 1146.67 | 142.31 | 1.214 | 0.984 (full:6) | 6.078 | 117/120 | 1 (1) | 2.50 | FAIL |
| eval_a | e3_eval_a_r1_table | table | 1171.62 | 138.53 | 1.241 | 1.005 (full:6) | 6.233 | 116/120 | 2 (1) | 2.44 | FAIL |
| eval_a | e3_eval_a_r2_full4 | full:4 | 1144.44 | 142.59 | 1.211 | 0.981 (full:6) | 4.720 | 118/120 | 0 (0) | 2.33 | PASS |
| eval_a | e3_eval_a_r2_full6 | full:6 | 1167.03 | 139.29 | 1.235 | 1.000 (full:6) | 6.423 | 117/120 | 0 (0) | 2.49 | PASS |
| eval_a | e3_eval_a_r2_off | off | 945.17 | 171.70 | 1.000 | 0.810 (full:6) | — | 116/120 | 0 (0) | 2.27 | PASS |
| eval_a | e3_eval_a_r2_s204 | sparse:4 | 1139.56 | 143.12 | 1.206 | 0.976 (full:6) | 4.575 | 117/120 | 1 (1) | 2.40 | FAIL |
| eval_a | e3_eval_a_r2_s206 | sparse:6 | 1145.83 | 142.57 | 1.212 | 0.982 (full:6) | 6.069 | 117/120 | 1 (1) | 2.51 | FAIL |
| eval_a | e3_eval_a_r2_table | table | 1172.12 | 139.73 | 1.240 | 1.004 (full:6) | 6.226 | 119/120 | 2 (1) | 2.46 | FAIL |
| eval_b | e3_eval_b_r1_full4 | full:4 | 1030.81 | 165.32 | 1.231 | 0.988 (full:6) | 4.726 | 116/120 | 0 (0) | 2.29 | PASS |
| eval_b | e3_eval_b_r1_full6 | full:6 | 1043.16 | 163.01 | 1.245 | 1.000 (full:6) | 6.409 | 114/120 | 0 (0) | 2.26 | PASS |
| eval_b | e3_eval_b_r1_off | off | 837.71 | 202.82 | 1.000 | 0.803 (full:6) | — | 113/120 | 0 (0) | 2.13 | PASS |
| eval_b | e3_eval_b_r1_s204 | sparse:4 | 1028.36 | 164.99 | 1.228 | 0.986 (full:6) | 4.584 | 114/120 | 1 (1) | 2.31 | FAIL |
| eval_b | e3_eval_b_r1_s206 | sparse:6 | 1042.38 | 163.62 | 1.244 | 0.999 (full:6) | 6.080 | 117/120 | 1 (1) | 2.30 | FAIL |
| eval_b | e3_eval_b_r1_table | table | 1043.69 | 163.25 | 1.246 | 1.001 (full:6) | 6.261 | 116/120 | 4 (2) | 2.26 | FAIL |
| eval_b | e3_eval_b_r2_full4 | full:4 | 1030.09 | 165.43 | 1.230 | 0.989 (full:6) | 4.726 | 116/120 | 0 (0) | 2.29 | PASS |
| eval_b | e3_eval_b_r2_full6 | full:6 | 1042.06 | 163.18 | 1.245 | 1.000 (full:6) | 6.409 | 114/120 | 0 (0) | 2.26 | PASS |
| eval_b | e3_eval_b_r2_off | off | 837.21 | 202.94 | 1.000 | 0.803 (full:6) | — | 113/120 | 0 (0) | 2.12 | PASS |
| eval_b | e3_eval_b_r2_s204 | sparse:4 | 1020.14 | 165.88 | 1.219 | 0.979 (full:6) | 4.580 | 114/120 | 1 (1) | 2.26 | FAIL |
| eval_b | e3_eval_b_r2_s206 | sparse:6 | 1035.53 | 164.59 | 1.237 | 0.994 (full:6) | 6.087 | 117/120 | 1 (1) | 2.30 | FAIL |
| eval_b | e3_eval_b_r2_table | table | 1048.06 | 162.43 | 1.252 | 1.006 (full:6) | 6.279 | 114/120 | 4 (2) | 2.26 | FAIL |
