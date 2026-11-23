# P2.4 scaling analysis

This is the offered CPU analysis alternative to preparing the Marlin ABI gate before P2.2 data.
The existing queued producer is unchanged. No kernel/model code, environment or GPU job is modified.

Once the controller has written its plan, run from final_project:

```sh
code/envs/hf/.venv/bin/python code/scripts/analyze_native_scaling.py --run results/P2/native_scaling_small_m70 --out results/P2/native_scaling_small_m70_audit
```

For the full grid, use its run directory and a separate analysis directory. Analysis can be rerun as
atomic unit results arrive. It reads only committed result.json files and leaves pending/skipped
cells explicit. No missing result becomes a zero speedup. Empty coverage is a pending report, not
an experiment PASS. Source/config/unit incompatibilities, duplicate units, missing reference gates
behind measured data and inconsistent raw accounting reject the input.

Outputs are scaling_audit.json, scaling_audit.md and speedup.csv. Input artifact and analyzer source
hashes are recorded. The analyzer independently reconstructs endpoint output deltas, loop/forward/
STALL counts, phase occupancy, graph capture/padding, context ranges and saved phase statistics.
It does not import the producer's summary helper. Host loop spans are disjoint and cannot exceed
the engine window; model CUDA events are nested and never added to those host spans.

For every measured pair:

`S_measured = (Pillar output slots / engine seconds) / (full output slots / engine seconds)`

The same data must satisfy the exact identity:

`S = (Pillar slots/request/loop) / (full slots/request/loop) × T_full_loop / T_Pillar_loop`.

All scheduler loops count, including STALL-only loops. A faster Pillar loop alone is insufficient.
The separate conditional steady-state estimate is:

`S_steady ≈ E[R] / (k+2) / (full slots/request/loop) × T_full_loop / T_Pillar_loop`.

The estimate is reported only with full-k round aggregates and no NORMAL occupancy. k+2 includes the
async VERIFY→STALL→DRAFT slot; aligned all-STALL iterations are not dropped. Reported threshold
`E[R]/((k+2)*full slots/request/loop)` is the break-even Pillar/full loop-time ratio under that model.
Finite window endpoints can cut cycles, so observed output/loop counts need not equal E[R]/(k+2).
The measured-minus-steady residual is a diagnostic, not a correctness test.

The JSON/Markdown/CSV also report fixed-cost sensitivity at E[R]=6.5 and7.5. For pure-phase windows,
`C_cycle = k*D_host + V_host + STALL_host + (k+2)*boundary_ms_per_loop`, where the measured engine
wall outside the saved disjoint host spans is amortized over its loops. Then
`S_scenario(R) = R*T_full_loop/(C_cycle*full_slots_per_request_per_loop)`.
This includes async waits in the phase where the host experiences them. Never add nested CUDA
model-event times to these host spans. In the first m70 naive window STALL averages8.862ms;
dropping it or substituting only CUDA draft/verify times substantially changes the denominator.

Mixed-phase windows do not identify pure VERIFY/STALL costs. Their scenario retains the observed
phase mix and uses `(k+2)*mean_loop_ms`; the method is explicit in JSON. Both methods hold costs,
contexts, graph banks and async behavior fixed when changing R; real acceptance can change those
costs. These are sensitivity scenarios, not measured reasoning speed. Scenarios with R>k+1 (both
requested values at k4) are unavailable. The observed endpoint speedup always remains separate.
When runtime preflight provenance is present, paired arms must also report identical physical
device memory, KV bytes/token and estimated pool capacity.

The producer exports round count/mean proposals/E[R]/acceptance but not a raw verifier-output ledger.
The analyzer checks those aggregate identities and labels their audit limit; it cannot independently
replay acceptance or verify emitted tokens. It reports the difference between endpoint output slots
and saved round count×E[R] without forcing equality. Logical output includes an async pending slot
and excludes provisional draft suffixes; this is not a text-quality or sampler exactness result.

Raw phase/model spans can show where model execution, graph padding and scheduling differ. They
cannot attribute wall-minus-model time exclusively to CPU: other GPU work, stream waits and overlap
remain. Mixed forwards cannot be split into separate draft and verification GPU latency from a single
event span. Context ranges and startup layout remain visible rather than treating all rows as exactly L.

One finite synthetic window is not an independent-run sample. No iteration bootstrap, confidence
interval, causal regime claim or reasoning acceptance claim is manufactured. Native strict correctness
remains FAIL regardless of any speedup cell. Standalone Marlin gates have their separate evidence;
this analysis does not implement quantized inference.
