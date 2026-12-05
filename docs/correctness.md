# What "lossless" means here, and what was checked

## The guarantee of the algorithm

Speculative sampling (Leviathan et al., 2023) keeps a draft token `x` with probability
`min(1, p(x)/q(x))` and, on rejection, draws from the normalized positive part of `p - q`. Here `p` is the
full model's probability for the next token and `q` the draft's. For any `q`, the emitted token is
distributed exactly as `p`. The draft therefore affects speed only.

Two consequences are easy to get wrong.

- **Same distribution, not same tokens.** We sample at temperature 0.6. A drafted run uses its random
  numbers in a different order from plain decoding, so it produces a different, equally valid sample, like
  the full model run with another seed. Individual answers can differ even under the same sampling law. This is why
  the accuracy bars of poster panel 6 are close but not identical.
- **The guarantee is about `p` as the verification pass computes it.** In 16-bit floating point on a GPU,
  the full model's probabilities depend slightly on the shape of the call that computes them (how many
  requests and positions are in the batch). Verification scores `k + 1` positions per request in one
  call; plain decoding scores one. The two calls agree to rounding error, not bit for bit: in a dedicated
  audit, single-position calls gave different filtered probabilities on 10,202 of 84,608 rows. "Lossless"
  in this project therefore means: distributed as the full model's verification pass. On the states we
  audited, that pass equals plain decoding of the same state in a call of the same shape.

## What every measured run is checked for

| Check | Applies to | What it shows |
|---|---|---|
| The two repeats produce identical tokens for every request | full model, 4-bit draft with full attention | The run is deterministic given the seed, including the 4-bit draft path. |
| CPU replay of 16 rounds of accept and reject decisions from recorded probabilities | drafts with sparse attention | The engine applied the acceptance rule to the probabilities it recorded. |
| Four stored verification states recomputed with ordinary decoding in a call of the same shape | drafts with sparse attention | Verification returns the same probabilities, bit for bit, as plain decoding of the same tokens on the same cache. |
| Sort-free sampler against the sorted reference, every row | the 45 instrumented runs | The faster top-k and top-p code selects the same tokens. |

All 294 measured runs in `experiments/poster/data/grid.csv` passed (column `validation`).
`experiments/poster/data/profile_checks.json` lists the instrumented runs.

## What was established earlier, on dedicated runs

- **Verification equals plain decoding on the same state.** On frozen engine states, verification returned
  probabilities bit-identical to plain decoding of the same tokens on the same cache in a call of the same
  shape: 84,608 of 84,608 rows, for both models.
- **The rejection step uses the draft's own probabilities.** Checked every round in instrumented runs.
- **The sort-free sampler is bitwise equal to the sorted one.** 2,572,706 of 2,572,706 filtered rows and
  1,586,339 of 1,586,339 draws matched in instrumented runs. Ties are handled, and the code falls back to
  sorting for settings it does not support. See `qspec/fast_warp.py` and `tests/test_fast_warp.py`.
- **The acceptance rule itself** is tested as pure functions in `tests/test_spec.py` and
  `tests/test_real_sampling.py`, including the exact output distribution on small vocabularies.

## What was not established

- **Agreement with an independent implementation.** Two reference tests compared the engine's output
  distribution with token-by-token decoding in other software. They failed for every setting, *including
  the unmodified model with no drafting*. The call-shape dependence described above, which exists in the
  engine before any of our changes, was shown to contribute; we did not isolate every cause. The tests
  therefore could not separate a drafting error from ordinary 16-bit rounding (verdict in
  `archive/results_summary/p7_20261129/ref_verdict.md`). The evidence we have is the narrower set of checks listed above. The
  diagnosis code is in `archive/` (`qspec_archive/p7_ref.py`).
- **Statistical equivalence of answer quality.** Panel 6 shows the drafts within the calculated sampling
  noise of one run of the full model (about 6 points on 60 problems). The band is a binomial standard
  error, not a measured spread: the two repeats of the full model share a seed and score identically
  (for example 24 of 30 twice at batch 4, where all four 4-bit runs scored 25 of 30). That is the absence of a detectable change, not a
  test of equivalence; 60 answers cannot detect a difference of two or three points.
- **Per-token checks on the timed runs.** The runs behind the speedups are timing-only: they skip
  per-token probability recording, because recording slows the engine. The checks above run on companion
  or instrumented runs of the same configuration.
