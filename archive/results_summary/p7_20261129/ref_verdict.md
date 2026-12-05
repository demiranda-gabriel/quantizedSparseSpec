# P7-ref verdict: the two failed reference tests are bf16 rounding noise, not a logic error (with stated gaps)

Full numbers and the pre-declared criteria are in `coord/status/P7_ref.md`. The two original tests stay FAILED; nothing was loosened.

- The Hugging Face test's own reference fails that test against itself: Hugging Face bf16 scored one token per call versus in 64-token chunks breaks the 0.02 / 0.01 bounds
  on 243 of 4096 rows (the engine: 267).
- Against a Hugging Face float64 reference, the engine in bf16 is as close as Hugging Face bf16 is: 347 to 362 rows outside the bounds versus 344 to 382.
- The engine cannot run float32 end to end (all its FlashInfer kernels are 16-bit only). Substitute: engine scheduling, paging, chunking and positions in float32 with torch
  versions of the kernels agree with float64 to a total variation of at most 8.3e-5 on 12,288 rows in 7 call shapes; each real kernel was checked separately in bf16.
- Free-running answers on Qwen3-1.7B: engine base 45 of 60 correct, vLLM 128 of 180; no detected difference.
- Two declared bounds were missed and are reported as missed (a float32 logit bound that Hugging Face float32 itself misses, and the first attention-kernel error bound).
- Separate issue: the shared engine environment lost its FlashInfer fork at 15:48 UTC (see the 15:5x note); my jobs worked around it without touching the environment.
