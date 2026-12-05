| Workload | T | B | Cap | Run | Setting | k | All tok/s | Scored tok/s | All/base | Scored/base | E[R] | Capped | Correct / scored | Token equality | CPU replay (proposals / outcomes) | Held matched / single |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| e2_code | 0.6 | 8 | 4096 | e2_code_b8_c4096_r1_base | bf16_full | — | 498.35 | 392.07 | 1.000 | 1.000 | — | 9/30 | — | unmeasured (single run) | — | — |
| e2_code | 0.6 | 8 | 4096 | e2_code_b8_c4096_r1_full4 | w4_full | 4 | 643.63 | 522.78 | 1.292 | 1.333 | 4.704 | 7/30 | — | unmeasured (single run) | — | — |
| e2_code | 0.6 | 8 | 4096 | e2_code_b8_c4096_r1_full6 | w4_full | 6 | 655.41 | 536.06 | 1.315 | 1.367 | 6.360 | 7/30 | — | unmeasured (single run) | — | — |
| e2_code | 0.6 | 8 | 4096 | e2_code_b8_c4096_r1_s202 | w4_sparse | 2 | 585.59 | 486.00 | 1.175 | 1.240 | 2.866 | 6/30 | — | unmeasured (single run) | PASS 256 / 128 | 96 of 96 / 91 of 96 |
| e2_code | 0.6 | 8 | 4096 | e2_code_b8_c4096_r1_s204 | w4_sparse | 4 | 629.40 | 514.07 | 1.263 | 1.311 | 4.470 | 8/30 | — | unmeasured (single run) | PASS 512 / 128 | 160 of 160 / 141 of 160 |
| e2_code | 0.6 | 8 | 4096 | e2_code_b8_c4096_r1_s206 | w4_sparse | 6 | 633.12 | 516.24 | 1.270 | 1.317 | 5.878 | 6/30 | — | unmeasured (single run) | PASS 768 / 128 | 224 of 224 / 211 of 224 |
| e2_math_t03 | 0.3 | 8 | 4096 | e2_math_t03_b8_c4096_r1_base | bf16_full | — | 494.72 | 458.99 | 1.000 | 1.000 | — | 38/60 | 22/60 | unmeasured (single run) | — | — |
| e2_math_t03 | 0.3 | 8 | 4096 | e2_math_t03_b8_c4096_r1_full4 | w4_full | 4 | 636.96 | 589.48 | 1.288 | 1.284 | 4.718 | 38/60 | 22/60 | unmeasured (single run) | — | — |
| e2_math_t03 | 0.3 | 8 | 4096 | e2_math_t03_b8_c4096_r1_full6 | w4_full | 6 | 647.04 | 592.01 | 1.308 | 1.290 | 6.382 | 38/60 | 22/60 | unmeasured (single run) | — | — |
| e2_math_t03 | 0.3 | 8 | 4096 | e2_math_t03_b8_c4096_r1_s202 | w4_sparse | 2 | 588.09 | 547.12 | 1.189 | 1.192 | 2.882 | 37/60 | 23/60 | unmeasured (single run) | PASS 256 / 128 | 96 of 96 / 91 of 96 |
| e2_math_t03 | 0.3 | 8 | 4096 | e2_math_t03_b8_c4096_r1_s204 | w4_sparse | 4 | 643.67 | 599.76 | 1.301 | 1.307 | 4.565 | 38/60 | 22/60 | unmeasured (single run) | PASS 512 / 128 | 160 of 160 / 151 of 160 |
| e2_math_t03 | 0.3 | 8 | 4096 | e2_math_t03_b8_c4096_r1_s206 | w4_sparse | 6 | 656.88 | 600.06 | 1.328 | 1.307 | 6.073 | 37/60 | 23/60 | unmeasured (single run) | PASS 768 / 128 | 224 of 224 / 207 of 224 |
| e2_math_t10 | 1.0 | 8 | 4096 | e2_math_t10_b8_c4096_r1_base | bf16_full | — | 494.98 | 462.65 | 1.000 | 1.000 | — | 37/60 | 23/60 | unmeasured (single run) | — | — |
| e2_math_t10 | 1.0 | 8 | 4096 | e2_math_t10_b8_c4096_r1_full4 | w4_full | 4 | 637.84 | 587.82 | 1.289 | 1.271 | 4.721 | 37/60 | 23/60 | unmeasured (single run) | — | — |
| e2_math_t10 | 1.0 | 8 | 4096 | e2_math_t10_b8_c4096_r1_full6 | w4_full | 6 | 651.17 | 604.69 | 1.316 | 1.307 | 6.402 | 37/60 | 23/60 | unmeasured (single run) | — | — |
| e2_math_t10 | 1.0 | 8 | 4096 | e2_math_t10_b8_c4096_r1_s202 | w4_sparse | 2 | 589.06 | 541.48 | 1.190 | 1.170 | 2.884 | 38/60 | 22/60 | unmeasured (single run) | PASS 256 / 128 | 96 of 96 / 87 of 96 |
| e2_math_t10 | 1.0 | 8 | 4096 | e2_math_t10_b8_c4096_r1_s204 | w4_sparse | 4 | 646.34 | 593.12 | 1.306 | 1.282 | 4.573 | 41/60 | 19/60 | unmeasured (single run) | PASS 512 / 128 | 160 of 160 / 135 of 160 |
| e2_math_t10 | 1.0 | 8 | 4096 | e2_math_t10_b8_c4096_r1_s206 | w4_sparse | 6 | 657.81 | 611.82 | 1.329 | 1.322 | 6.067 | 36/60 | 24/60 | unmeasured (single run) | PASS 768 / 128 | 224 of 224 / 196 of 224 |
| e2_prose | 0.6 | 8 | 4096 | e2_prose_b8_c4096_r1_base | bf16_full | — | 517.00 | 444.30 | 1.000 | 1.000 | — | 0/30 | — | PASS | — | — |
| e2_prose | 0.6 | 8 | 4096 | e2_prose_b8_c4096_r1_full4 | w4_full | 4 | 651.45 | 538.65 | 1.260 | 1.212 | 4.525 | 0/30 | — | unmeasured (single run) | — | — |
| e2_prose | 0.6 | 8 | 4096 | e2_prose_b8_c4096_r1_full6 | w4_full | 6 | 657.83 | 573.13 | 1.272 | 1.290 | 6.049 | 0/30 | — | unmeasured (single run) | — | — |
| e2_prose | 0.6 | 8 | 4096 | e2_prose_b8_c4096_r1_s202 | w4_sparse | 2 | 589.55 | 514.63 | 1.140 | 1.158 | 2.785 | 0/30 | — | FAIL (expected: top-k tie order) | PASS 256 / 128 | 96 of 96 / 82 of 96 |
| e2_prose | 0.6 | 8 | 4096 | e2_prose_b8_c4096_r1_s204 | w4_sparse | 4 | 620.95 | 495.42 | 1.201 | 1.115 | 4.250 | 0/30 | — | FAIL (expected: top-k tie order) | PASS 512 / 128 | 160 of 160 / 118 of 160 |
| e2_prose | 0.6 | 8 | 4096 | e2_prose_b8_c4096_r1_s206 | w4_sparse | 6 | 602.26 | 501.74 | 1.165 | 1.129 | 5.396 | 0/30 | — | FAIL (expected: top-k tie order) | PASS 768 / 128 | 224 of 224 / 180 of 224 |
| e2_prose | 0.6 | 8 | 4096 | e2_prose_b8_c4096_r2_base | bf16_full | — | 517.28 | 444.54 | 1.000 | 1.000 | — | 0/30 | — | PASS | — | — |
| e2_prose | 0.6 | 8 | 4096 | e2_prose_b8_c4096_r2_s202 | w4_sparse | 2 | 591.21 | 515.50 | 1.143 | 1.160 | 2.786 | 1/30 | — | FAIL (expected: top-k tie order) | PASS 256 / 128 | 96 of 96 / 81 of 96 |
| e2_prose | 0.6 | 8 | 4096 | e2_prose_b8_c4096_r2_s204 | w4_sparse | 4 | 620.52 | 535.08 | 1.200 | 1.204 | 4.252 | 0/30 | — | FAIL (expected: top-k tie order) | PASS 512 / 128 | 160 of 160 / 128 of 160 |
| e2_prose | 0.6 | 8 | 4096 | e2_prose_b8_c4096_r2_s206 | w4_sparse | 6 | 603.21 | 533.99 | 1.166 | 1.201 | 5.425 | 1/30 | — | FAIL (expected: top-k tie order) | PASS 768 / 128 | 224 of 224 / 173 of 224 |
