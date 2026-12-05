"""Role dispatcher for the adaptive engine: several gated draft row counts and separate
plain/score target graph banks. Built from the unchanged overlay components; process-local.
"""
from __future__ import annotations
from collections import defaultdict


def tensors_equal(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and bool((a == b).all())


def make_factory(native, state, banks, extra_manifests, record):
    """Return a replacement for `serve.model.w4_draft.make_aligned_w4_dispatcher`.

    native: the overlay module `serve.model.w4_draft` (with the versioned manifest loader installed).
    state: adaptive_cache.AttentionState shared with the installed attention methods.
    banks: adaptive.graph_banks(...). extra_manifests: further Marlin proofs for other row counts.
    record: dict filled with what was built, for the run result.
    """
    import torch
    from safetensors import safe_open
    from serve.model.graph_model import CUDAGraphModelWrapper

    class DualTargetWrapper(CUDAGraphModelWrapper):
        """Plain graphs (no score pass) and score graphs (VERIFY that records attention scores)."""
        def __init__(self, model):
            super().__init__(model)
            self.score_runners = defaultdict(list)
            self.score_bsz = None

        def capture_scores(self, sizes):
            plain, plain_bsz = self.graph_runners, self.captured_bsz
            self.graph_runners = defaultdict(list)
            state.scores = True
            try:
                self.capture(sizes)
            finally:
                state.scores = False
                self.score_runners, self.score_bsz = self.graph_runners, self.captured_bsz
                self.graph_runners, self.captured_bsz = plain, plain_bsz

        def forward(self, **kwargs):
            if not state.scores:
                return super().forward(**kwargs)
            plain, plain_bsz = self.graph_runners, self.captured_bsz
            self.graph_runners, self.captured_bsz = self.score_runners, self.score_bsz
            try:
                return super().forward(**kwargs)
            finally:
                self.graph_runners, self.captured_bsz = plain, plain_bsz

    class AdaptiveRoleDispatcher(native.AlignedWeightRoleDispatcher):
        def set_request_roles(self, roles):
            super().set_request_roles(roles)
            names = {r.name if hasattr(r, 'name') else r for r in roles} - {'STALL'}
            state.scores = names == {'VERIFY'} and state.verify_scores

    def factory(target, kv_pool, budget, graph_enabled, prefill_query_cap=256):
        if not graph_enabled or budget.mode != 'w4':
            raise ValueError('Adaptive engine requires the W4 draft and CUDA graphs')
        if target.kv_cache is not kv_pool:
            raise ValueError('Target KVPool not attached')
        if prefill_query_cap not in banks['target_plain']:
            raise ValueError('Prefill graph size missing from the declared bank')
        primary = budget.manifest
        backend = native.MarlinBackend(primary)
        def load(manifest):
            out = {}
            for index, path in enumerate(manifest.layer_paths):
                with safe_open(str(path), framework='pt', device='cpu') as f:
                    out[index] = {name: (f.get_tensor(name + '.weight_packed'), f.get_tensor(name + '.weight_scale')) for name in native.PROJECTIONS}
            return out
        weights = load(primary)
        rows = set(primary.rows)
        proofs = [dict(path=str(primary.path), plan_fingerprint=primary.plan_fingerprint, rows=list(primary.rows), role='primary')]
        for path in extra_manifests:
            needed = tuple(sorted(set(banks['draft']) - rows))
            extra = native.load_manifest(path, target.config, ())
            if (extra.layout, extra.abi_binary_sha256, extra.torch_version, extra.cuda_version) != (
                    primary.layout, primary.abi_binary_sha256, primary.torch_version, primary.cuda_version):
                raise ValueError('Extra Marlin proof differs in layout, binary or runtime')
            other = load(extra)
            for index in weights:
                for name in native.PROJECTIONS:
                    if not all(tensors_equal(a, b) for a, b in zip(weights[index][name], other[index][name])):
                        raise ValueError('Extra Marlin proof covers different packed weights')
            del other
            rows |= set(extra.rows)
            proofs.append(dict(path=str(extra.path), plan_fingerprint=extra.plan_fingerprint, rows=list(extra.rows),
                               role='row proof, packed tensors byte-identical to primary', newly_covered=[r for r in needed if r in extra.rows]))
        if not set(banks['draft']) <= rows:
            raise ValueError(f'Draft row counts without a Marlin proof:{sorted(set(banks["draft"]) - rows)}')
        device_weights = {i: {n: (p.to(target.device), s.to(target.device)) for n, (p, s) in layer.items()} for i, layer in weights.items()}
        del weights
        def linear(index, name, original):
            N, K = primary.layout[name]
            packed, scales = device_weights[index][name]
            return native.PackedDraftLinear(packed, scales, N, K, tuple(banks['draft']), backend)
        before = native.target_snapshot(target, True)
        view = native.build_detached_view(target, linear, before)
        t = DualTargetWrapper(target)
        d = CUDAGraphModelWrapper(view)
        t.max_padded_ratio = 1.
        d.max_padded_ratio = 8.   # any 1..32 rows pads to a gated Marlin row count; never eager
        state.scores = False
        t.capture(banks['target_plain'])
        d.capture(banks['draft'])
        t.capture_scores(banks['target_scores'])
        if t.captured_bsz.tolist() != banks['target_plain'] or t.score_bsz.tolist() != banks['target_scores'] or d.captured_bsz.tolist() != banks['draft']:
            raise RuntimeError('Required role graph bank was not captured')
        native.assert_target_unchanged(target, before, True)
        free, total = torch.cuda.mem_get_info()
        if free < 1024 ** 3:
            raise RuntimeError('Less than 1 GiB remaining after role capture')
        result = AdaptiveRoleDispatcher(t, d)
        result.budget = budget
        result.target_weight_snapshot = before
        result.role_banks = dict(target=banks['target_plain'], target_scores=banks['target_scores'], draft=banks['draft'])
        result.capture_memory = dict(free_bytes=free, total_bytes=total)
        record.update(marlin_proofs=proofs, role_banks=result.role_banks, capture_memory=result.capture_memory,
                      draft_max_padded_ratio=d.max_padded_ratio, target_max_padded_ratio=t.max_padded_ratio)
        return result
    return factory
