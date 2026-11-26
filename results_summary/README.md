# Result summaries

Small files copied from the run directories behind every number in `report/`. The raw run directories
(per-round ledgers, iteration timings, probability traces) are not in the repository. Arm names:
`bf16_full` = base model, `bf16_sparse` = sparse attention draft, `w4_sparse` = 4-bit weights + sparse
attention draft, `w4_full` = 4-bit weights with full attention draft.

| Path | What it holds |
|---|---|
| `optimized_engine/integrated_report.md` | The headline: Qwen3-8B, four arms, batch 8/16, answers up to 4,096/8,192 tokens, optimized loop. Throughput, ratio to base, E[R], per-phase times, the fixed-input oracle, and which timings were re-measured after a scheduler restart. |
| `optimized_engine/overhead_report.md`, `trials.json` | Before/after comparison of the loop optimizations and the profile behind them. One command in this report uses a space-separated `--arms`; the current CLI takes a comma list. |
| `original_engine/<run>/real_summary.{json,md}` | Runs on the engine before the loop optimizations: the four-arm runs (`4arm`), the context-share sweep (`budget0p10/0p20/0p40`), and answers up to 8,192 tokens (`v4_cap8192`, `w4full_cap8192`, `budget0p20_cap8192`). Budget runs have no base arm; reports divide by the base arm of the run with the same answer limit. |
| `p4_20261126/qwen3_8b/<run>/` | Runs of 26 November 2026 on the optimized engine (`real_summary.{json,md}`): sparse attention keeping 20% of the context (`b20_<cap>_<batch>_r*`, each with its own base arm), the second four-arm run with 8,192-token answers (`int_8192_b8_r2c`), and runs with per-token records (`instr_*` at 5%, `instr20_*` at 20%). A trailing `c` marks a run repeated after a scheduler failure. |
| `p4_20261126/qwen3_1p7b/real_1p7b_report.{md,json}` | Qwen3-1.7B, four arms, optimized loop, batch 8/16, two runs each, with the list of arms measured before and after the scheduler failure. |
| `p4_20261126/audit/audit_report.{md,json}` | Sampled held-state audit on the optimized loop: verification probabilities against ordinary decoding calls on the same cached state, for 4-bit + sparse at 20% and 5% and for 4-bit alone. |
| `p4_20261126/step_grid_report.{md,json}` | Step-time grid for both models and all arms in one engine (the step-speedup figure reads the `rows` of the JSON). |
| `qwen3_1p7b/real_summary.{json,md}` | (Earlier run, original loop.) Qwen3-1.7B real-prompt run (k = 8, answers up to 16,384 tokens, per-token checks on). |
| `report_inputs/step_speedups.json`, `acceptance_alpha.json` | Values plotted in the step-speedup and acceptance figures. |
| `report_inputs/workload_8b.json` | The frozen 60-request Qwen3-8B workload (paths inside are relative to the project directory). |
