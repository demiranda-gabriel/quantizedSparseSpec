# P2.9 real-prompt workload and accounting

This first boundary prepares inputs and CPU state rules. It does not run model inference or establish
sampling/model exactness. The synthetic controller remains unchanged.

Source: results/A/pilot_vllm_bf16,30 committed observations (10 AIME/20 MATH),35-249 prompt tokens.
The loader uses the exact committed token IDs, requires matching record identities and DONE, and
re-tokenizes pinned questions with the thinking chat template to verify question/gold linkage. Dataset
gold comes from pinned prepared splits. Source records/token/config files, model/dataset manifest and
generation EOS config are fingerprinted. Model revision remains70d244cc86ccca08cf5af4e1e306ecf908b1ad5e.

Project sampling is T=.6,top_p=.95,top_k20,repetition_penalty1,output cap16384. EOS IDs151643/151645 come
from the pinned generation config. EOS is included in committed token counts; EOS wins if it coincides
with the cap. A capped observation is truncated and the shared qspec.grade grader marks it incorrect,
matching the existing project's grading policy. Grading runs outside the measured inference window.

The default plan repeats each source problem twice with deterministic observation IDs and new per-request
seeds, yielding60 scored observations. The first observation preserves its source seed. All arms share
that exact scored multiset. Explicit --samples-per-problem1 gives30 scored observations, sufficient for
B8/B16; B32 requires enough repeated observations and rejects an undersized scored pool.

For continuous full-slot operation, all scored observations enter FIFO before fillers. After all scored
observations are assigned, cycle the same prompt pool as explicitly marked fillers until all scored
observations terminate. Primary accuracy uses the fixed scored set. Report both total committed output
throughput and scored-output goodput, filler completions/tokens, active/occupied-batch distributions and
unfinished tails. Fillers do not silently increase the primary accuracy denominator. Stopping/censoring
and refill work remain explicit. No full-batch result is fabricated if KV allocation fails.

The real scheduler must refill at committed aligned boundaries: target-only BF16 prefill of replacements,
then rejoin every slot to the next DRAFT phase. Ordinary NORMAL/DRAFT mixing remains a hard rejection.
Fixed-k proposal work may extend provisionally beyond EOS/cap, but verification commits only the inclusive
EOS/cap prefix and rolls back the remainder before retirement. Request/candidate/commit accounting must
be tested on rejected EOS, accepted EOS, bonus EOS, partial cap and refill boundaries.

Prepared CPU plan:

```sh
code/envs/hf/.venv/bin/python code/scripts/prepare_aligned_real_workload.py --samples-per-problem 2 --out results/P2/real_workload_1p7b/workload.json
```

Actual30-problem preparation and14 CPU tests pass. Fingerprint
e034f7fa9caca4f898ccaaa999ff8e6dfc4ed77ff261ad3d6ed0a7c761152e7f.
Next boundary: stochastic project warp/exact batched rejection and native real refill/retirement execution.

The stochastic math boundary now passes16 CPU tests, including a30,000-sequence two-token joint-law
check. `real_sampling.verify_batched` consumes actual warped p/q and independent per-observation
proposal/target/accept/correction streams, accepts with min(1,p/q), and samples the positive residual
on first rejection. Categorical CDFs use FP64 and handle u=0/zero-mass plateaus explicitly. The native
adapter may pass a separately sampled target bonus. EOS/cap clipping happens before cache rollback;
accepted-EOS/cap prefixes do not falsely count a later correction or bonus. This establishes the pure
sampling law, not the native GPU/cache or W4-to-q connection. Those remain separate gates.
