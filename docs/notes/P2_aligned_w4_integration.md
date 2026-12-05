# P2.6 aligned-phase W4 integration contract

Design only. No engine integration is applied. The accompanying
`third_party_patches/sparsespec_aligned_w4_contract.patch` is an unapplied interface scaffold;
its new entry points deliberately raise NotImplementedError. Defaults stay unchanged. It identifies
where implementation starts after P2.2 reveals a useful regime; it is not a runnable W4 engine.
The stored diff uses zero context; validate with `git apply --check --unidiff-zero` from the pinned
upstream checkout. Validation does not apply it.

| Touchpoint | Concrete change |
|---|---|
| serve/model/w4_draft.py, new | Validated P2.5 manifest loader, PackedDraftLinear, view builder, role dispatcher, resource budget |
| serve/run.py: run_inference | Optional draft_weight_manifest; reject non-TP1/non-pillar/non-naive scope; reserve target+W4+scratch before KV sizing; build role-specific graph wrappers |
| serve/scheduler/scheduler.py: run | Pass CPU request roles to dispatcher before register_input; keep native stream barriers and one shared KV phase flip |
| serve/model/graph_model.py | Reuse existing capture/forward implementation twice; no mutable captured weight toggle; explicit per-role token banks |
| serve/model/model.py | Reuse Transformer/Attention/FeedForward and existing merged attributes; no target linear/attention arithmetic change |

First require P2.5 PASS for all28 layers, all four fused matrices, BF16 kernel ABI, graph input refresh,
exact code/scale reconstruction and the frozen output tolerances. A one-layer gate is insufficient
for a full-model manifest. Check format/version, source/checkpoint hashes, tensor shapes, bias=false,
group128, no act-order/zero points, runtime package/binary identity and workspace requirements.
The original quantizer revision is unknown in the existing artifact; preserve that provenance.

Load only the P2.5 Marlin packed weights/scales. Allocate persistent empty group-index/zero tensors,
Marlin workspace and predeclared outputs per query bank. Reuse the gate's uint4b8/BF16/full-K/FP32
reduction/no-atomic flags. No runtime repack, dtype conversion, layer discovery or weight.data swap.

Construct a separate W4 view of the already merged target. Root, ModuleList, blocks, self_attn and
mlp containers must be distinct. **Plain copy.copy(nn.Module) is insufficient**: its _modules mapping
is shared and replacing a projection can mutate the BF16 target. Either construct fresh containers
or explicitly copy module/parameter/buffer registries before replacing children. Share embeddings,
lm_head, RMSNorm/QK-norm tensors, config, TP1 communicator metadata and the single KVPool by reference.
Replace only self_attn.wqkv/o_proj and mlp.w12/down_proj. Snapshot target parameter identities, bytes
and module registries before/after construction and all draft forwards. Do not rerun merge/to/load on
the shared target or mutate the shared config to select a weight role.

Build target and draft CUDAGraphModelWrappers over those views. Each wrapper captures both KV metadata
phases. Start with target banks {b,b*(k+1),prefill_query_cap} and draft bank {b}, deduplicated/sorted;
record any padding/fallback. This removes the old72→128 padding at b8/k8, so matched BF16 controls
must use the same banks. Capture the actual role's fixed weight pointers; changing request_type only
controls attention, not linear weights. Existing dynamic attention metadata must be exercised in
NORMAL/DRAFT/VERIFY replay gates, since capture currently initializes NORMAL dummy metadata.

The scheduler supplies its CPU request statuses before register_input. Ignore STALL rows because
they have no queries; DRAFT selects the W4 wrapper, NORMAL/VERIFY the BF16 wrapper. Reject a forward
containing both weight roles in this prototype. Never silently quantize target rows or use BF16 for
part of an intended W4 draft. Both wrappers reference the identical KVPool; scheduler still flips
its metadata phase exactly once per iteration. Async selected indices/snapshots and VERIFY→STALL
mapping retain native ordering. Separate role workspaces must not race; no per-iteration device
synchronization is added merely to select roles.

Capacity accounting must include conservative target storage (native nominal1.7B accounting can
undercount a separately allocated head), about.677GiB W4 block weights, persistent Marlin buffers,
extra role graphs, request probabilities, selected indices, fixed wrappers and transient sampler
space. A512k/512k index variant adds1.3125GiB over stock at1.7B and affects generated strides.
Deduct explicit reserves before KV sizing; compare actual allocated/free memory after initialization
and fail if the documented headroom is not available. Header arithmetic is preflight, not a proof
of safe fit. Do not reclaim target weight memory based on tied config without actual storage alias
verification. The contract patch intentionally delegates this calculation to an unimplemented budget
helper rather than advertising a magic memory fraction.

Cache contract: old committed KV is BF16 target history. Draft writes only the pending/proposed suffix.
BF16 verification recomputes [pending]+proposals at every layer and overwrites that suffix. Accepted
KV comes from verification; rejects retract suffix state; correction/bonus stays pending. Feed the
actual W4 q to rejection, with identical target/draft warping. Dense quant-only control needs its own
full-history draft mode, not budget=1 in the limited sparse selected-index representation.

Implementation gates, in order:

1. Manifest rejection tests and tiny-model CPU registry/alias tests; mixed-role batches fail closed.
2. Every target linear remains BF16; W4 outputs match P2.5 on all bank/phase/replay-input changes.
3. BF16 no-quant role-dispatch control matches native conditionals; compare graph/eager per role.
4. Poison draft suffix, snapshot older KV, then verify accepted/rejected/EOS/cap/all-accepted paths;
   exercise VERIFY/STALL indices and both metadata phases. Check emitted-path target probabilities.
5. Matched aligned full, BF16 sparse, W4 dense and W4 sparse measurements with identical graph banks,
   sampler/cohort/context and memory policy; charge routing, verification, STALL and head costs.

P2.5 is a linear gate, not native exactness. Existing native strict FAIL remains until the agreed
full conditional/cache gate passes. Only then consider mixed-row gather/split/scatter routing and
broader scheduling; that is the second E1 milestone, not part of this scaffold.
