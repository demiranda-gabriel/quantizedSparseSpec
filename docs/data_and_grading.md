# Data, prompts, and grading

Run these commands from `final_project/` with
`HF_HOME=/lus/eagle/projects/HetRxnEnergy/demiranda/projects/tinyML/final_project/hf_cache`.
Use `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2` on the login node. These commands do not load model weights.

Prepare data, tokenizers/configs, and the 0.6B/1.7B safetensors cache from a networked shell:

```sh
uv run --project code/envs/hf python code/scripts/prepare_data.py --out results/T0.2
```

`--skip-weights` prepares the small data/prompt gate without downloading weights. Normal reruns
reuse pinned revisions and resumable Hub downloads. Do not remove `qspec_manifest.json` between
experiments: it records exact dataset and model revisions. Prepared Arrow datasets live in
`hf_cache/prepared/<name>/<revision>/`, independently of Hub metadata services.

Recheck data, counts, development membership, and both real tokenizer templates offline:

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run --project code/envs/hf python code/scripts/prepare_data.py --verify-only --out results/T0.2/codex_offline
```

Outputs include `gate.json`, readable thinking prompts in `gate.md`, and normalized
`problems.jsonl`, `development.jsonl`, and `held_out.jsonl`. The 100-problem MATH development
split is proportional by difficulty level with fixed seed 20261122. Its 400-example complement
is held out from development. AIME I/II IDs are namespaced separately; gold strings preserve
leading zeros. Prompts include the question and the approved boxed-answer instruction, never
gold answers or source solutions.

```python
from qspec.data import load_benchmark, load_tokenizer, math_development_split, format_prompt

math = load_benchmark("math500")  # prepared/offline by default
dev, held_out = math_development_split(math)
tokenizer = load_tokenizer("Qwen/Qwen3-1.7B")
prompt = format_prompt(dev[0], tokenizer)  # explicitly enables thinking
# A Problem unpacks as (problem_id, problem, gold_answer, meta).
```

Other names are `aime2024`, `aime2025-i`, `aime2025-ii`, `aime2025` (both), and `all` (560).
The individual IDs/splits/configs are declared in `qspec.data.DATASETS`.

Grading returns extracted text, correctness, and the grading path:

```python
from qspec.grade import grade_answer
result = grade_answer(dev[0].gold_answer, generated_text, truncated=False)
```

The last brace-balanced box after `</think>` is used. When that tag is absent the whole
output is considered; missing-box fallback uses the last nonempty answer line. An incomplete
final box cannot be rescued by an earlier box. Truncation always overrides correctness.
Math-Verify receives gold first and prediction second, with explicit LaTeX/expression parsers.
Literal names use strict text equality to avoid symbolic-product false positives. The fallback
normalizes only whitespace, outer math delimiters, and a whole-answer `\text{...}` wrapper.
Missing-box extraction is heuristic; reviewer adversarial cases remain part of the task gate.

```sh
uv run --project code/envs/hf pytest code/tests/test_data.py code/tests/test_grade.py -q
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run --project code/envs/hf python code/scripts/check_grader.py --out results/T0.3
```
