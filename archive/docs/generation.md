# A1 generation and A2 handoff

Run from `final_project/`. `gen_vllm.py` and `gen_hf.py` share the same CLI. They use BF16
activations/KV, the pinned base tokenizer, thinking enabled, temperature 0.6, top-p 0.95,
top-k 20, and repetition penalty 1. Each request is one sample, with a stable SHA256-derived
seed from (base seed, problem ID, sample index); seeds do not depend on quantization/backend.

Queue the first pilot through Claude (Codex cannot submit from its sandbox):

```sh
code/scripts/hqsub.sh A2_bf16 vllm 3 -- code/scripts/gen_vllm.py --model Qwen/Qwen3-1.7B --quant bf16 --dataset pilot --n-samples 1 --seed 20261122 --batch-size 8 --max-new-tokens 16384 --smoke-first --out results/A/pilot_vllm_bf16
```

`--smoke-first` gates the pilot on a separate 0.6B process: three problems at 32 output tokens,
same backend, stored under `<out>/A1_smoke`. The parent loads no target weights before this
child passes. Completed smoke samples are also resumable. CPU tests use canned outputs;
this first-GPU test remains an explicit pending gate until run.

After W4 export and T0.4 validation finish:

```sh
code/scripts/hqsub.sh A2_w4 vllm 3 -- code/scripts/gen_vllm.py --model Qwen/Qwen3-1.7B --quant gptq-w4g128 --dataset pilot --n-samples 1 --seed 20261122 --max-new-tokens 16384 --smoke-first --out results/A/pilot_vllm_w4
```

The same HF command supplies the BF16/W4/W3 same-backend controls; change `--quant` and `--out`
for each setting and wait for its export before submission:

```sh
code/scripts/hqsub.sh A2_hf_w3 hf 3 -- code/scripts/gen_hf.py --model Qwen/Qwen3-1.7B --quant gptq-w3g128 --dataset pilot --n-samples 1 --seed 20261122 --max-new-tokens 16384 --smoke-first --out results/A/pilot_hf_w3
```

`--dataset pilot` picks five AIME24, five AIME25, and 20 examples stratified by level from the
approved 100-example MATH development set. The AIME problems come first. `--problems N` limits
this order. Other dataset names follow `qspec.data`; `--n-samples` supports repeated sampling.
The default model context is max selected prompt length + output cap (16,633 for this pilot).

Default checkpoint paths are pinned cached base snapshots for BF16, and
`models/Qwen3-1.7B/<setting>/{packed,dense}` for vLLM/HF. Default quantized paths require the
export's `DONE` sentinel; `--model-path` overrides the path for a known complete checkpoint.
HF loads reconstructed weights with the original base architecture/config, so export metadata
does not accidentally enable compression hooks. vLLM detects the packed format from its config.

vLLM submits pending requests in chunks of eight by default, with a separate SamplingParams
seed for every request. `--batch-size` changes that bound; eight long 16k histories fit the
40 GB pilot budget more comfortably than 32. Rows commit as each chunk completes. HF controls
remain sequential (`--batch-size 1`). vLLM `wall_time_s` is the chunk's synchronized elapsed
time divided by its request count, an amortized throughput quantity rather than request latency.
Summing it counts each chunk exactly once. Backend/batch scope is explicit in config.json.

CPU/tokenizer-only preparation (use the backend's matching environment):

```sh
uv run --project code/envs/vllm python code/scripts/gen_vllm.py --dataset pilot --out results/A/check_vllm --dry-run
uv run --project code/envs/hf python code/scripts/gen_hf.py --dataset pilot --quant gptq-w3g128 --out results/A/check_hf --dry-run
uv run --project code/envs/hf pytest code/tests/test_generation.py -q
```

Each completed sample flushes/fsyncs `tokens.jsonl`, then `records.jsonl`. Token rows contain
exactly `problem_id, dataset, sample_idx, quant, prompt_token_ids, output_token_ids`.
`GenerationRecord.token_ids_path` is the absolute sidecar path. B can stream newline-complete
rows and join on the four sample-key fields; a matching evaluation record is the commit marker.

A small `pending.json` journal recovers a sample's original tokens, timing, and grade if preempted
between the two flushes. Incomplete final JSONL fragments are repaired; corruption in completed
rows is an error. Duplicate/concurrent writers and incompatible resumes are rejected. Repeat
the same command to skip committed samples; use a fresh output directory for changed settings.
The run manifest freezes revision, prompt IDs, sampling, backend version, checkpoint metadata
hashes, and implementation hashes; unrelated new git commits do not invalidate a resume.

`summary.json` updates after each sample. `DONE` is written only after all requested samples,
including after recovery of the last sample. A 2,700-second default budget stops *between*
samples; rerun until DONE. Preemption inside a generation recomputes only that unfinished sample.

Raw output IDs preserve special tokens and EOS. Thinking counts through the first `</think>`;
answer counts the remaining IDs, including terminal EOS. Missing `</think>` means all output
is counted as thinking. Both counts sum to total output length. EOS is completed; cap termination
is truncated and always graded incorrect. Timing is the synchronized generation call including
prefill/scheduling (amortized across vLLM chunks); setup, grading, and disk writes are excluded.
