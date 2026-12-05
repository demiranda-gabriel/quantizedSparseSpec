"""Graph/eager smoke for every role variant of the adaptive engine on the allocated GPU.

Same comparison and tolerances as `w4_preflight.integration_preflight`; additionally covers
the score-recording and plain VERIFY graph banks and several (batch, k) geometries.
Not an exactness certificate.
"""
from __future__ import annotations


def adaptive_preflight(model, kv_pool, state, *, cases, vocab, seed):
    import torch
    from serve.request.request import Request
    from serve.request.kv_cache_ptr.pillar import PillarCachePtr
    if model.target.kv_cache is not model.draft.kv_cache or model.kv_cache is not kv_pool:
        raise RuntimeError('Role views do not share one target-history KVPool')
    device = model.device
    physical = kv_pool._physical_mem_gpu
    phase = kv_pool.phase
    saved = (state.draft_full, state.verify_scores, state.select_sparse, state.scores)
    checks = []

    def compare(got, expected):
        if not torch.isfinite(got).all() or not torch.isfinite(expected).all():
            raise AssertionError('Nonfinite integration output')
        r = expected.float()
        d = got.float() - r
        rms = r.square().mean().sqrt().clamp_min(1e-12)
        l2 = float(d.norm() / r.norm().clamp_min(1e-12))
        scaled = float((d.abs() / (.02 * r.abs() + .02 * rms)).max())
        if l2 > .01 or scaled > 1:
            raise AssertionError(f'Integration graph/eager tolerance failed:{l2}/{scaled}')
        return dict(relative_l2=l2, max_scaled_error=scaled)

    try:
        for batch, k in cases:
            sequence = max(16, k + 2)
            pages = batch * sequence
            if kv_pool.page_size != 1 or pages >= kv_pool.capacity:
                raise RuntimeError('Preflight KV geometry unsupported')
            original = physical[:, :pages].clone()
            generator = torch.Generator(device=device).manual_seed(seed + 991 + batch * 31 + k)
            initial = torch.randn(original.shape, device=device, dtype=original.dtype, generator=generator)
            i32 = lambda v: torch.tensor(v, dtype=torch.int32, device=device)

            def inputs(role, sparse):
                q = k + 1 if role == 'VERIFY' else 1
                indptr = i32([i * sequence for i in range(batch + 1)])
                args = dict(token_ids=torch.randint(0, vocab, (batch * q,), dtype=torch.int32, device=device, generator=generator),
                            pos_offsets=i32([sequence - q] * batch), token_indptr=i32([i * q for i in range(batch + 1)]),
                            kv_indices=torch.arange(pages, dtype=torch.int32, device=device), kv_indptr=indptr,
                            kv_len_arr=i32([sequence] * batch))
                flat = PillarCachePtr.draft_kv_indices_tensor_buf
                if sparse and role != 'NORMAL':
                    flat[..., :pages] = torch.arange(pages, dtype=torch.int32, device=device)
                    args.update(request_type=i32([getattr(Request.ReqExecType, role).value] * batch),
                                verify_kv_indptr=i32([i * sequence if role == 'VERIFY' else 0 for i in range(batch)]),
                                flatten_indices=flat, flatten_indices_len=pages if role == 'DRAFT' else 0,
                                all_kv_len_arr=i32([sequence] * batch), all_kv_indptr=indptr)
                else:
                    args.update(request_type=i32([0] * batch), verify_kv_indptr=i32([0] * batch), flatten_indices=flat,
                                flatten_indices_len=0, all_kv_len_arr=i32([sequence] * batch), all_kv_indptr=indptr)
                old = i32([i * sequence + j for i in range(batch) for j in range(sequence - q)])
                suffix = i32([i * sequence + j for i in range(batch) for j in range(sequence - q, sequence)])
                return args, old, suffix

            try:
                for metadata_phase in (0, 1):
                    kv_pool.phase_idx = metadata_phase
                    for role, sparse in (('NORMAL', False), ('DRAFT', False), ('DRAFT', True), ('VERIFY', False), ('VERIFY', True)):
                        args, old, suffix = inputs(role, sparse)
                        wrapper = model.draft if role == 'DRAFT' else model.target
                        state.verify_scores = sparse and role == 'VERIFY'
                        state.scores = state.verify_scores
                        physical[:, :pages].copy_(initial)
                        wrapper.register_input(**args)
                        expected = wrapper.eager_runner(**args)[:batch * (k + 1 if role == 'VERIFY' else 1)].clone()
                        expected_suffix = physical.index_select(1, suffix).clone()
                        if not torch.equal(physical.index_select(1, old), initial.index_select(1, old)):
                            raise AssertionError('Eager role wrote committed prefix')
                        physical[:, :pages].copy_(initial)
                        if role == 'VERIFY':
                            physical[:, suffix] = float('nan')
                        before = (int(wrapper.num_captured_tokens), int(wrapper.num_total_tokens))
                        model.set_request_roles([role] * batch)
                        model.register_input(**args)
                        got = model(**args)[:expected.shape[0]].clone()
                        if int(wrapper.num_captured_tokens) - before[0] != int(wrapper.num_total_tokens) - before[1]:
                            raise AssertionError('Preflight geometry did not run from a captured graph')
                        error = compare(got, expected)
                        if not torch.equal(physical.index_select(1, old), initial.index_select(1, old)):
                            raise AssertionError('Graph role wrote committed prefix')
                        suffix_error = compare(physical.index_select(1, suffix), expected_suffix)
                        checks.append(dict(batch=batch, k=k, phase=metadata_phase, role=role, sparse_tags=sparse, scores=state.scores,
                                           graph_eager=error, suffix_graph_eager=suffix_error, old_prefix_exact=True,
                                           poison_overwritten=role == 'VERIFY'))
                torch.cuda.synchronize()
            finally:
                physical[:, :pages].copy_(original)
                torch.cuda.synchronize()
    finally:
        kv_pool.phase_idx = phase
        state.draft_full, state.verify_scores, state.select_sparse, state.scores = saved
    return dict(status='PASS', checks=checks, shared_kv=True, tolerances=dict(relative_l2=.01, rtol=.02, atol_rms=.02),
                scope='Local role/replay/prefix/poison smoke for plain and score graph banks. Not an exactness certificate.')
