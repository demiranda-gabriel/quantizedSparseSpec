# P7 Task 1: fair request loading in the main benchmark

Qwen3-8B, one A100, math workload, timing mode. New = `--refill-chunk-per-event` (prefill chunk = batch query budget // requests admitted in that refill event, same for every arm). Old = original harness (chunk = 256 // batch for every refill), from the P5/P6 runs of the same cell. Values are repeat 1 / repeat 2; every ratio uses the base of its own cohort.

| B | Cap | Setting | New tok/s | New ratio to base | New prefill share | Old tok/s | Old ratio to base | Old prefill share | Validation |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| 16 | 1024 | base | 972 / 974 | 1.000 / 1.000 | 2.4% / 2.3% | 959 / 973 | 1.000 / 1.000 | 3.7% / 2.3% | repeat pair token-equal: PASS |
| 16 | 1024 | 4-bit alone k4 | 1174 / 1175 | 1.208 / 1.206 | 3.1% / 3.1% | 1082 / 1083 | 1.128 / 1.114 | 10.9% / 10.9% | repeat pair token-equal: PASS |
| 16 | 1024 | 4-bit alone k6 | 1194 / 1195 | 1.228 / 1.227 | 3.2% / 3.2% | 1100 / 1103 | 1.147 / 1.133 | 10.3% / 10.3% | repeat pair token-equal: PASS |
| 16 | 1024 | 4-bit + sparse 20% k4 | 1141 / 1149 | 1.174 / 1.179 | 3.3% / 3.2% | 1055 / 1063 | 1.099 / 1.092 | 10.9% / 10.1% | companion PASS: CPU replay 1024 proposals / 256 outcomes; held state 320 of 320 matched-width rows equal |
| 16 | 1024 | 4-bit + sparse 20% k6 | 1148 / 1134 | 1.181 / 1.164 | 3.1% / 3.3% | 1048 / 1055 | 1.093 / 1.084 | 11.1% / 10.8% | companion PASS: CPU replay 1536 proposals / 256 outcomes; held state 448 of 448 matched-width rows equal |
| 24 | 1024 | base | 1316 / 1320 | 1.000 / 1.000 | 3.6% / 3.4% | — / — | — / — | — / — | repeat pair token-equal: PASS |
| 24 | 1024 | 4-bit alone k4 | 1491 / 1484 | 1.133 / 1.124 | 4.6% / 4.7% | — / — | — / — | — / — | repeat pair token-equal: PASS |
| 24 | 1024 | 4-bit alone k6 | 1473 / 1476 | 1.119 / 1.119 | 4.5% / 4.4% | — / — | — / — | — / — | repeat pair token-equal: PASS |
| 24 | 1024 | 4-bit + sparse 20% k4 | 1467 / 1474 | 1.115 / 1.117 | 4.6% / 4.4% | — / — | — / — | — / — | companion PASS: CPU replay 1536 proposals / 384 outcomes; held state 480 of 480 matched-width rows equal |
| 24 | 1024 | 4-bit + sparse 20% k6 | 1429 / 1432 | 1.086 / 1.085 | 4.7% / 4.6% | — / — | — / — | — / — | companion PASS: CPU replay 2304 proposals / 384 outcomes; held state 672 of 672 matched-width rows equal |
| 32 | 1024 | base | 1643 / 1648 | 1.000 / 1.000 | 4.2% / 4.1% | 1647 / 1648 | 1.000 / 1.000 | 4.1% / 4.1% | repeat pair token-equal: PASS |
| 32 | 1024 | 4-bit alone k4 | 1745 / 1756 | 1.062 / 1.065 | 5.5% / 5.4% | 1439 / 1438 | 0.874 / 0.873 | 22.5% / 22.6% | repeat pair token-equal: PASS |
| 32 | 1024 | 4-bit alone k6 | 1757 / 1755 | 1.069 / 1.065 | 5.5% / 5.6% | 1405 / 1403 | 0.853 / 0.851 | 24.4% / 24.5% | repeat pair token-equal: PASS |
| 32 | 1024 | 4-bit + sparse 20% k4 | 1751 / 1738 | 1.066 / 1.055 | 5.8% / 6.0% | 1335 / 1326 | 0.811 / 0.805 | 28.1% / 28.8% | companion PASS: CPU replay 2048 proposals / 512 outcomes; held state 640 of 640 matched-width rows equal |
| 32 | 1024 | 4-bit + sparse 20% k6 | 1744 / 1748 | 1.061 / 1.061 | 5.7% / 5.7% | 1297 / 1337 | 0.788 / 0.811 | 29.3% / 27.8% | companion PASS: CPU replay 3072 proposals / 512 outcomes; held state 896 of 896 matched-width rows equal |
| 16 | 2048 | base | 937 / 937 | 1.000 / 1.000 | 1.2% / 1.2% | 925 / 925 | 1.000 / 1.000 | 2.5% / 2.5% | repeat pair token-equal: PASS |
| 16 | 2048 | 4-bit alone k4 | 1118 / 1122 | 1.193 / 1.197 | 1.6% / 1.5% | 1078 / 1079 | 1.165 / 1.167 | 5.3% / 5.2% | repeat pair token-equal: PASS |
| 16 | 2048 | 4-bit alone k6 | 1132 / 1137 | 1.209 / 1.213 | 1.6% / 1.6% | 1095 / 1092 | 1.179 / 1.174 | 5.4% / 5.3% | repeat pair token-equal: PASS |
| 16 | 2048 | 4-bit + sparse 20% k4 | 1133 / 1132 | 1.209 / 1.207 | 1.7% / 1.6% | 1081 / 1081 | 1.169 / 1.168 | 5.9% / 6.0% | companion PASS: CPU replay 1024 proposals / 256 outcomes; held state 320 of 320 matched-width rows equal |
| 16 | 2048 | 4-bit + sparse 20% k6 | 1133 / 1135 | 1.210 / 1.211 | 1.6% / 1.7% | 1090 / 1088 | 1.174 / 1.170 | 5.9% / 5.9% | companion PASS: CPU replay 1536 proposals / 256 outcomes; held state 448 of 448 matched-width rows equal |
| 24 | 2048 | base | 1252 / 1254 | 1.000 / 1.000 | 1.8% / 1.7% | 1237 / 1238 | 1.000 / 1.000 | 3.0% / 2.9% | repeat pair token-equal: PASS |
| 24 | 2048 | 4-bit alone k4 | 1403 / 1411 | 1.121 / 1.125 | 2.2% / 2.1% | 1284 / 1282 | 1.038 / 1.035 | 10.9% / 11.1% | repeat pair token-equal: PASS |
| 24 | 2048 | 4-bit alone k6 | 1390 / 1390 | 1.111 / 1.109 | 2.1% / 2.2% | 1281 / 1279 | 1.036 / 1.033 | 9.8% / 9.9% | repeat pair token-equal: PASS |
| 24 | 2048 | 4-bit + sparse 20% k4 | 1457 / 1451 | 1.164 / 1.157 | 2.3% / 2.4% | 1297 / 1302 | 1.048 / 1.052 | 12.5% / 12.3% | companion PASS: CPU replay 1536 proposals / 384 outcomes; held state 480 of 480 matched-width rows equal |
| 24 | 2048 | 4-bit + sparse 20% k6 | 1429 / 1426 | 1.141 / 1.137 | 2.4% / 2.5% | 1293 / 1297 | 1.046 / 1.048 | 11.4% / 11.3% | companion PASS: CPU replay 2304 proposals / 384 outcomes; held state 672 of 672 matched-width rows equal |
| 8 | 4096 | base | 495 / 496 | 1.000 / 1.000 | 0.4% / 0.4% | 495 / 495 | 1.000 / 1.000 | 0.8% / 0.8% | repeat pair token-equal: PASS |
| 8 | 4096 | 4-bit alone k4 | 636 / 641 | 1.283 / 1.291 | 0.5% / 0.5% | — / — | — / — | — / — | repeat pair token-equal: PASS |
| 8 | 4096 | 4-bit alone k6 | 648 / 652 | 1.309 / 1.315 | 0.5% / 0.5% | 649 / 648 | 1.312 / 1.310 | 1.2% / 1.2% | repeat pair token-equal: PASS |
| 8 | 4096 | 4-bit + sparse 20% k4 | 651 / 651 | 1.315 / 1.313 | 0.5% / 0.5% | 649 / 646 | 1.313 / 1.305 | 1.1% / 1.1% | companion PASS: CPU replay 512 proposals / 128 outcomes; held state 160 of 160 matched-width rows equal |
| 8 | 4096 | 4-bit + sparse 20% k6 | 661 / 660 | 1.334 / 1.331 | 0.5% / 0.5% | 657 / 656 | 1.328 / 1.325 | 1.2% / 1.2% | companion PASS: CPU replay 768 proposals / 128 outcomes; held state 224 of 224 matched-width rows equal |
| 16 | 4096 | base | 874 / 876 | 1.000 / 1.000 | 0.7% / 0.6% | 861 / 859 | 1.000 / 1.000 | 1.9% / 1.9% | repeat pair token-equal: PASS |
| 16 | 4096 | 4-bit alone k4 | 1027 / 1033 | 1.175 / 1.179 | 0.8% / 0.8% | — / — | — / — | — / — | repeat pair token-equal: PASS |
| 16 | 4096 | 4-bit alone k6 | 1036 / 1040 | 1.185 / 1.188 | 0.8% / 0.8% | 1016 / 1016 | 1.180 / 1.183 | 2.9% / 2.9% | repeat pair token-equal: PASS |
| 16 | 4096 | 4-bit + sparse 20% k4 | 1096 / 1093 | 1.253 / 1.248 | 0.9% / 0.8% | 1069 / 1069 | 1.241 / 1.244 | 3.1% / 3.1% | companion PASS: CPU replay 1024 proposals / 256 outcomes; held state 320 of 320 matched-width rows equal |
| 16 | 4096 | 4-bit + sparse 20% k6 | 1114 / 1101 | 1.274 / 1.258 | 0.9% / 0.9% | 1083 / 1079 | 1.257 / 1.256 | 3.3% / 3.1% | companion PASS: CPU replay 1536 proposals / 256 outcomes; held state 448 of 448 matched-width rows equal |

Batch 32 at cap 2,048 does not fit the matched KV pool (73,664-73,792 pages needed, 72,654 available) and was not run. Batch 24 at cap 1,024 and 4-bit alone k4 at cap 4,096 have no old-harness run.

Validation: 21 of 21 dense repeat pairs (base, 4-bit alone k4/k6) token-equal; 28 of 28 sparse companions PASS (CPU decision replay of 16 rounds + held-state audit at 4 VERIFY states).
