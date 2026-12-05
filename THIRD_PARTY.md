# Third-party software and assets

The MIT licence in `LICENSE` covers the code written for this project. The items below belong to their
authors and keep their own licences.

## Not included in this repository (cloned or installed during setup)

| Item | Role | Licence |
|---|---|---|
| [SparseSpec](https://github.com/sspec-project/SparseSpec), commit `5c9616c` | The serving engine and its sparse attention | Apache-2.0 |
| [FlashInfer fork](https://github.com/happierpig/flashinfer-ai), commit `fd1c44a` | GPU attention kernels used by SparseSpec | Apache-2.0 |
| vLLM 0.12.0 | Provides the Marlin 4-bit kernel and GPU sampling utilities | Apache-2.0 |
| llm-compressor | GPTQ quantization | Apache-2.0 |
| PyTorch 2.9.0, Transformers 4.57.6 | Model code and tensors | BSD-3-Clause, Apache-2.0 |
| Qwen3-1.7B and Qwen3-8B | The models that were measured | Apache-2.0 |
| MATH-500, AIME 2024, AIME 2025 (full sets) | Benchmark problems | See each dataset card on Hugging Face |

The licences in this table are as stated by each project at the pinned version; check them before reuse.

## Included in this repository

| Path | Item | Licence |
|---|---|---|
| `third_party_patches/*.patch` | Patches against SparseSpec. They contain lines of SparseSpec source as context and are derivative works of it. | Apache-2.0 for the upstream lines (text in `third_party_patches/LICENSE-APACHE-2.0`); MIT for our additions |
| `experiments/poster/data/workloads/*.json` | 30 benchmark problems (20 from `HuggingFaceH4/MATH-500`, 10 from `HuggingFaceH4/aime_2024` and `opencompass/AIME2025`) as tokenized prompts with their reference answers. Dataset revisions are in `experiments/poster/data/hf_revisions.json`. | The problems belong to their sources (MATH dataset of Hendrycks et al.; AIME problems of the Mathematical Association of America). They are included as a small excerpt for reproducibility; see each dataset card before reuse. |
| `poster/theme/` | [Gemini](https://github.com/anishathalye/gemini) beamerposter theme by Anish Athalye | MIT, see `poster/theme/LICENSE.md` |
| `poster/fonts/Lato-*.ttf` | Lato typeface by Łukasz Dziedzic | SIL Open Font License 1.1, see `poster/fonts/OFL.txt` |

The MIT logo in the poster header is drawn from the shapes of the official logo file. It is a trademark of
the Massachusetts Institute of Technology and is used here only to identify the course.
