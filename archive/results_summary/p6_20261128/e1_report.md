| Workload | T | B | Cap | Run | Setting | k | All tok/s | Scored tok/s | All/base | Scored/base | E[R] | Capped | Correct / scored | Token equality | CPU replay (proposals / outcomes) | Held matched / single |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| pilot | 0.6 | 16 | 2048 | e1_pilot_b16_c2048_r1_base | bf16_full | — | 935.85 | 849.96 | 1.000 | 1.000 | — | 50/80 | 30/80 | unmeasured (single run) | — | — |
| short_workload | 0.6 | 16 | 2048 | e1_short_b16_c2048_r1_base | bf16_full | — | 939.71 | 795.50 | 1.000 | 1.000 | — | 12/60 | 48/60 | PASS | — | — |
| short_workload | 0.6 | 16 | 2048 | e1_short_b16_c2048_r1_full4 | w4_full | 4 | 1126.39 | 991.60 | 1.199 | 1.247 | 4.712 | 9/60 | 51/60 | PASS | — | — |
| short_workload | 0.6 | 16 | 2048 | e1_short_b16_c2048_r1_full6 | w4_full | 6 | 1143.87 | 983.38 | 1.217 | 1.236 | 6.391 | 7/60 | 53/60 | PASS | — | — |
| short_workload | 0.6 | 16 | 2048 | e1_short_b16_c2048_r1_s204 | w4_sparse | 4 | 1122.01 | 982.46 | 1.194 | 1.235 | 4.589 | 10/60 | 50/60 | FAIL (expected: top-k tie order) | PASS 1024 / 256 | 320 of 320 / 300 of 320 |
| short_workload | 0.6 | 16 | 2048 | e1_short_b16_c2048_r1_s206 | w4_sparse | 6 | 1129.79 | 982.99 | 1.202 | 1.236 | 6.090 | 13/60 | 47/60 | FAIL (expected: top-k tie order) | PASS 1536 / 256 | 448 of 448 / 425 of 448 |
| short_workload | 0.6 | 16 | 2048 | e1_short_b16_c2048_r2_base | bf16_full | — | 940.41 | 796.09 | 1.000 | 1.000 | — | 12/60 | 48/60 | PASS | — | — |
| short_workload | 0.6 | 16 | 2048 | e1_short_b16_c2048_r2_full4 | w4_full | 4 | 1126.27 | 991.49 | 1.198 | 1.245 | 4.712 | 9/60 | 51/60 | PASS | — | — |
| short_workload | 0.6 | 16 | 2048 | e1_short_b16_c2048_r2_full6 | w4_full | 6 | 1145.57 | 984.84 | 1.218 | 1.237 | 6.391 | 7/60 | 53/60 | PASS | — | — |
| short_workload | 0.6 | 16 | 2048 | e1_short_b16_c2048_r2_s204 | w4_sparse | 4 | 1124.76 | 973.04 | 1.196 | 1.222 | 4.590 | 8/60 | 52/60 | FAIL (expected: top-k tie order) | PASS 1024 / 256 | 320 of 320 / 301 of 320 |
| short_workload | 0.6 | 16 | 2048 | e1_short_b16_c2048_r2_s206 | w4_sparse | 6 | 1136.20 | 993.91 | 1.208 | 1.248 | 6.090 | 11/60 | 49/60 | FAIL (expected: top-k tie order) | PASS 1536 / 256 | 448 of 448 / 419 of 448 |
| short_workload | 0.6 | 32 | 2048 | e1_short_b32_c2048_r1_base | bf16_full | — | 1446.21 | 1143.71 | 1.000 | 1.000 | — | 8/60 | 52/60 | PASS | — | — |
| short_workload | 0.6 | 32 | 2048 | e1_short_b32_c2048_r1_full2 | w4_full | 2 | 1487.14 | 1152.40 | 1.028 | 1.008 | 2.921 | 8/60 | 52/60 | PASS | — | — |
| short_workload | 0.6 | 32 | 2048 | e1_short_b32_c2048_r1_full3 | w4_full | 3 | 1531.22 | 1174.66 | 1.059 | 1.027 | 3.830 | 9/60 | 51/60 | PASS | — | — |
| short_workload | 0.6 | 32 | 2048 | e1_short_b32_c2048_r1_full4 | w4_full | 4 | 1529.59 | 1199.74 | 1.058 | 1.049 | 4.714 | 7/60 | 53/60 | PASS | — | — |
| short_workload | 0.6 | 32 | 2048 | e1_short_b32_c2048_r1_full6 | w4_full | 6 | 1535.48 | 1153.35 | 1.062 | 1.008 | 6.390 | 10/60 | 50/60 | PASS | — | — |
| short_workload | 0.6 | 32 | 2048 | e1_short_b32_c2048_r1_s202 | w4_sparse | 2 | 1476.27 | 1136.31 | 1.021 | 0.994 | 2.886 | 8/60 | 52/60 | FAIL (expected: top-k tie order) | PASS 1024 / 512 | 384 of 384 / 364 of 384 |
| short_workload | 0.6 | 32 | 2048 | e1_short_b32_c2048_r1_s203 | w4_sparse | 3 | 1536.89 | 1245.15 | 1.063 | 1.089 | 3.772 | 7/60 | 53/60 | FAIL (expected: top-k tie order) | PASS 1536 / 512 | 512 of 512 / 473 of 512 |
| short_workload | 0.6 | 32 | 2048 | e1_short_b32_c2048_r1_s204 | w4_sparse | 4 | 1559.33 | 1170.80 | 1.078 | 1.024 | 4.592 | 7/60 | 53/60 | FAIL (expected: top-k tie order) | PASS 2048 / 512 | 640 of 640 / 595 of 640 |
| short_workload | 0.6 | 32 | 2048 | e1_short_b32_c2048_r1_s206 | w4_sparse | 6 | 1569.77 | 1159.24 | 1.085 | 1.014 | 6.111 | 10/60 | 50/60 | FAIL (expected: top-k tie order) | PASS 3072 / 512 | 896 of 896 / 849 of 896 |
| short_workload | 0.6 | 32 | 2048 | e1_short_b32_c2048_r2_base | bf16_full | — | 1445.31 | 1143.01 | 1.000 | 1.000 | — | 8/60 | 52/60 | PASS | — | — |
| short_workload | 0.6 | 32 | 2048 | e1_short_b32_c2048_r2_full2 | w4_full | 2 | 1494.16 | 1157.84 | 1.034 | 1.013 | 2.921 | 8/60 | 52/60 | PASS | — | — |
| short_workload | 0.6 | 32 | 2048 | e1_short_b32_c2048_r2_full3 | w4_full | 3 | 1529.61 | 1173.42 | 1.058 | 1.027 | 3.830 | 9/60 | 51/60 | PASS | — | — |
| short_workload | 0.6 | 32 | 2048 | e1_short_b32_c2048_r2_full4 | w4_full | 4 | 1533.79 | 1203.03 | 1.061 | 1.053 | 4.714 | 7/60 | 53/60 | PASS | — | — |
| short_workload | 0.6 | 32 | 2048 | e1_short_b32_c2048_r2_full6 | w4_full | 6 | 1532.63 | 1151.22 | 1.060 | 1.007 | 6.390 | 10/60 | 50/60 | PASS | — | — |
| short_workload | 0.6 | 32 | 2048 | e1_short_b32_c2048_r2_s202 | w4_sparse | 2 | 1484.51 | 1164.93 | 1.027 | 1.019 | 2.885 | 9/60 | 51/60 | FAIL (expected: top-k tie order) | PASS 1024 / 512 | 384 of 384 / 363 of 384 |
| short_workload | 0.6 | 32 | 2048 | e1_short_b32_c2048_r2_s203 | w4_sparse | 3 | 1560.58 | 1149.73 | 1.080 | 1.006 | 3.762 | 9/60 | 51/60 | FAIL (expected: top-k tie order) | PASS 1536 / 512 | 512 of 512 / 469 of 512 |
| short_workload | 0.6 | 32 | 2048 | e1_short_b32_c2048_r2_s204 | w4_sparse | 4 | 1554.32 | 1142.45 | 1.075 | 1.000 | 4.574 | 12/60 | 48/60 | FAIL (expected: top-k tie order) | PASS 2048 / 512 | 640 of 640 / 590 of 640 |
| short_workload | 0.6 | 32 | 2048 | e1_short_b32_c2048_r2_s206 | w4_sparse | 6 | 1550.06 | 1158.45 | 1.072 | 1.014 | 6.080 | 14/60 | 46/60 | FAIL (expected: top-k tie order) | PASS 3072 / 512 | 896 of 896 / 849 of 896 |
| workload | 0.6 | 16 | 2048 | e1_math_b16_c2048_r1_base | bf16_full | — | 925.09 | 849.19 | 1.000 | 1.000 | — | 55/60 | 5/60 | PASS | — | — |
| workload | 0.6 | 16 | 2048 | e1_math_b16_c2048_r1_full4 | w4_full | 4 | 1078.13 | 991.71 | 1.165 | 1.168 | 4.701 | 56/60 | 4/60 | PASS | — | — |
| workload | 0.6 | 16 | 2048 | e1_math_b16_c2048_r1_s204 | w4_sparse | 4 | 1081.40 | 992.90 | 1.169 | 1.169 | 4.550 | 55/60 | 5/60 | FAIL (expected: top-k tie order) | PASS 1024 / 256 | 320 of 320 / 289 of 320 |
| workload | 0.6 | 16 | 2048 | e1_math_b16_c2048_r2_base | bf16_full | — | 925.32 | 849.41 | 1.000 | 1.000 | — | 55/60 | 5/60 | PASS | — | — |
| workload | 0.6 | 16 | 2048 | e1_math_b16_c2048_r2_full4 | w4_full | 4 | 1079.49 | 992.96 | 1.167 | 1.169 | 4.701 | 56/60 | 4/60 | PASS | — | — |
| workload | 0.6 | 16 | 2048 | e1_math_b16_c2048_r2_s204 | w4_sparse | 4 | 1080.94 | 979.96 | 1.168 | 1.154 | 4.553 | 56/60 | 4/60 | FAIL (expected: top-k tie order) | PASS 1024 / 256 | 320 of 320 / 281 of 320 |
| workload | 0.6 | 16 | 2048 | e1_math_b16_c2048_k6_r1_base | bf16_full | — | 928.69 | 852.49 | 1.000 | 1.000 | — | 55/60 | 5/60 | PASS | — | — |
| workload | 0.6 | 16 | 2048 | e1_math_b16_c2048_k6_r1_full6 | w4_full | 6 | 1094.87 | 1005.15 | 1.179 | 1.179 | 6.365 | 56/60 | 4/60 | PASS | — | — |
| workload | 0.6 | 16 | 2048 | e1_math_b16_c2048_k6_r1_s206 | w4_sparse | 6 | 1090.19 | 986.45 | 1.174 | 1.157 | 6.013 | 56/60 | 4/60 | FAIL (expected: top-k tie order) | PASS 1536 / 256 | 448 of 448 / 397 of 448 |
| workload | 0.6 | 16 | 2048 | e1_math_b16_c2048_k6_r2_base | bf16_full | — | 930.18 | 853.86 | 1.000 | 1.000 | — | 55/60 | 5/60 | PASS | — | — |
| workload | 0.6 | 16 | 2048 | e1_math_b16_c2048_k6_r2_full6 | w4_full | 6 | 1091.79 | 1002.31 | 1.174 | 1.174 | 6.365 | 56/60 | 4/60 | PASS | — | — |
| workload | 0.6 | 16 | 2048 | e1_math_b16_c2048_k6_r2_s206 | w4_sparse | 6 | 1088.12 | 984.25 | 1.170 | 1.153 | 6.002 | 57/60 | 3/60 | FAIL (expected: top-k tie order) | PASS 1536 / 256 | 448 of 448 / 405 of 448 |
| workload | 0.6 | 24 | 2048 | e1_math_b24_c2048_r1_base | bf16_full | — | 1236.81 | 1009.46 | 1.000 | 1.000 | — | 55/60 | 5/60 | PASS | — | — |
| workload | 0.6 | 24 | 2048 | e1_math_b24_c2048_r1_full4 | w4_full | 4 | 1283.83 | 1045.76 | 1.038 | 1.036 | 4.706 | 55/60 | 5/60 | PASS | — | — |
| workload | 0.6 | 24 | 2048 | e1_math_b24_c2048_r1_full6 | w4_full | 6 | 1281.19 | 1047.41 | 1.036 | 1.038 | 6.352 | 56/60 | 4/60 | PASS | — | — |
| workload | 0.6 | 24 | 2048 | e1_math_b24_c2048_r1_s204 | w4_sparse | 4 | 1296.63 | 1052.01 | 1.048 | 1.042 | 4.531 | 56/60 | 4/60 | FAIL (expected: top-k tie order) | PASS 1536 / 384 | 480 of 480 / 426 of 480 |
| workload | 0.6 | 24 | 2048 | e1_math_b24_c2048_r1_s206 | w4_sparse | 6 | 1293.34 | 1047.62 | 1.046 | 1.038 | 5.974 | 55/60 | 5/60 | FAIL (expected: top-k tie order) | PASS 2304 / 384 | 672 of 672 / 605 of 672 |
| workload | 0.6 | 24 | 2048 | e1_math_b24_c2048_r2_base | bf16_full | — | 1237.71 | 1010.19 | 1.000 | 1.000 | — | 55/60 | 5/60 | PASS | — | — |
| workload | 0.6 | 24 | 2048 | e1_math_b24_c2048_r2_full4 | w4_full | 4 | 1281.58 | 1043.93 | 1.035 | 1.033 | 4.706 | 55/60 | 5/60 | PASS | — | — |
| workload | 0.6 | 24 | 2048 | e1_math_b24_c2048_r2_full6 | w4_full | 6 | 1278.82 | 1045.47 | 1.033 | 1.035 | 6.352 | 56/60 | 4/60 | PASS | — | — |
| workload | 0.6 | 24 | 2048 | e1_math_b24_c2048_r2_s204 | w4_sparse | 4 | 1302.05 | 1055.27 | 1.052 | 1.045 | 4.529 | 55/60 | 5/60 | FAIL (expected: top-k tie order) | PASS 1536 / 384 | 480 of 480 / 427 of 480 |
| workload | 0.6 | 24 | 2048 | e1_math_b24_c2048_r2_s206 | w4_sparse | 6 | 1296.68 | 1046.78 | 1.048 | 1.036 | 5.984 | 56/60 | 4/60 | FAIL (expected: top-k tie order) | PASS 2304 / 384 | 672 of 672 / 603 of 672 |
| workload | 0.6 | 32 | 1024 | e1_math_b32_c1024_r1_base | bf16_full | — | 1646.01 | 1543.14 | 1.000 | 1.000 | — | 60/60 | 0/60 | PASS | — | — |
| workload | 0.6 | 32 | 1024 | e1_math_b32_c1024_r1_full2 | w4_full | 2 | 1411.51 | 1308.26 | 0.858 | 0.848 | 2.914 | 60/60 | 0/60 | PASS | — | — |
| workload | 0.6 | 32 | 1024 | e1_math_b32_c1024_r1_full3 | w4_full | 3 | 1451.91 | 1341.45 | 0.882 | 0.869 | 3.822 | 60/60 | 0/60 | PASS | — | — |
| workload | 0.6 | 32 | 1024 | e1_math_b32_c1024_r1_s202 | w4_sparse | 2 | 1301.45 | 1188.64 | 0.791 | 0.770 | 2.875 | 59/60 | 1/60 | FAIL (expected: top-k tie order) | PASS 1024 / 512 | 384 of 384 / 354 of 384 |
| workload | 0.6 | 32 | 1024 | e1_math_b32_c1024_r1_s203 | w4_sparse | 3 | 1408.20 | 1299.73 | 0.856 | 0.842 | 3.730 | 60/60 | 0/60 | FAIL (expected: top-k tie order) | PASS 1536 / 512 | 512 of 512 / 470 of 512 |
| workload | 0.6 | 32 | 1024 | e1_math_b32_c1024_r2_base | bf16_full | — | 1646.77 | 1543.84 | 1.000 | 1.000 | — | 60/60 | 0/60 | PASS | — | — |
| workload | 0.6 | 32 | 1024 | e1_math_b32_c1024_r2_full2 | w4_full | 2 | 1407.77 | 1304.79 | 0.855 | 0.845 | 2.914 | 60/60 | 0/60 | PASS | — | — |
| workload | 0.6 | 32 | 1024 | e1_math_b32_c1024_r2_full3 | w4_full | 3 | 1454.91 | 1344.23 | 0.883 | 0.871 | 3.822 | 60/60 | 0/60 | PASS | — | — |
| workload | 0.6 | 32 | 1024 | e1_math_b32_c1024_r2_s202 | w4_sparse | 2 | 1305.80 | 1203.69 | 0.793 | 0.780 | 2.873 | 60/60 | 0/60 | FAIL (expected: top-k tie order) | PASS 1024 / 512 | 384 of 384 / 351 of 384 |
| workload | 0.6 | 32 | 1024 | e1_math_b32_c1024_r2_s203 | w4_sparse | 3 | 1336.07 | 1217.92 | 0.811 | 0.789 | 3.743 | 60/60 | 0/60 | FAIL (expected: top-k tie order) | PASS 1536 / 512 | 512 of 512 / 465 of 512 |
| workload | 0.6 | 32 | 1024 | e1_profile_b32_c1024_r1_base (profile) | bf16_full | — | 1586.44 | 1487.29 | 1.000 | 1.000 | — | 60/60 | 0/60 | unmeasured (single run) | — | — |
| workload | 0.6 | 32 | 1024 | e1_profile_b32_c1024_r1_full4 (profile) | w4_full | 4 | 1326.30 | 1224.46 | 0.836 | 0.823 | 4.699 | 60/60 | 0/60 | unmeasured (single run) | — | — |
