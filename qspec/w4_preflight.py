"""Allocated-GPU local integration smoke; no claim of full sampler/model exactness."""
from __future__ import annotations


def integration_preflight(model,kv_pool,*,batch,k,vocab,seed,cache_mode):
    import torch
    from serve.request.request import Request
    from serve.request.kv_cache_ptr.pillar import PillarCachePtr
    if model.target.kv_cache is not model.draft.kv_cache or model.kv_cache is not kv_pool:
        raise RuntimeError('Role views do not share one target-history KVPool')
    sequence=max(16,k+2);pages=batch*sequence
    if kv_pool.page_size!=1 or pages>=kv_pool.capacity:raise RuntimeError('Preflight KV geometry unsupported')
    device=model.device;physical=kv_pool._physical_mem_gpu;phase=kv_pool.phase
    original=physical[:,:pages].clone();generator=torch.Generator(device=device).manual_seed(seed+991)
    initial=torch.randn(original.shape,device=device,dtype=original.dtype,generator=generator)
    checks=[]
    def compare(got,expected):
        if not torch.isfinite(got).all() or not torch.isfinite(expected).all():raise AssertionError('Nonfinite integration output')
        r=expected.float();d=got.float()-r;rms=r.square().mean().sqrt().clamp_min(1e-12)
        l2=float(d.norm()/r.norm().clamp_min(1e-12))
        scaled=float((d.abs()/(.02*r.abs()+.02*rms)).max())
        if l2>.01 or scaled>1:raise AssertionError(f'Integration graph/eager tolerance failed:{l2}/{scaled}')
        return dict(relative_l2=l2,max_scaled_error=scaled)
    def inputs(role):
        q=k+1 if role=='VERIFY' else 1
        i32=lambda v:torch.tensor(v,dtype=torch.int32,device=device)
        indptr=i32([i*sequence for i in range(batch+1)])
        args=dict(token_ids=torch.randint(0,vocab,(batch*q,),dtype=torch.int32,device=device,generator=generator),
                  pos_offsets=i32([sequence-q]*batch),token_indptr=i32([i*q for i in range(batch+1)]),
                  kv_indices=torch.arange(pages,dtype=torch.int32,device=device),kv_indptr=indptr,
                  kv_len_arr=i32([sequence]*batch))
        if cache_mode=='pillar':
            flat=PillarCachePtr.draft_kv_indices_tensor_buf
            flat[...,:pages]=torch.arange(pages,dtype=torch.int32,device=device)
            args.update(request_type=i32([getattr(Request.ReqExecType,role).value]*batch),
                        verify_kv_indptr=i32([i*sequence if role=='VERIFY' else 0 for i in range(batch)]),
                        flatten_indices=flat,flatten_indices_len=pages if role=='DRAFT' else 0,
                        all_kv_len_arr=i32([sequence]*batch),all_kv_indptr=indptr)
        elif cache_mode=='pillar_full_draft':
            # w4_full: every role uses the full-KV kernel tag 0 path; no sparse indices or score dump.
            if getattr(PillarCachePtr,'FULL_DRAFT_ATTENTION',None) is None:raise RuntimeError('Full-draft attention not installed')
            args.update(request_type=i32([0]*batch),verify_kv_indptr=i32([0]*batch),
                        flatten_indices=PillarCachePtr.draft_kv_indices_tensor_buf,flatten_indices_len=0,
                        all_kv_len_arr=i32([sequence]*batch),all_kv_indptr=indptr)
        elif cache_mode!='full':raise ValueError('Unknown preflight cache mode')
        old=i32([i*sequence+j for i in range(batch) for j in range(sequence-q)])
        suffix=i32([i*sequence+j for i in range(batch) for j in range(sequence-q,sequence)])
        return args,old,suffix
    try:
        for metadata_phase in (0,1):
            kv_pool.phase_idx=metadata_phase
            for role in ('NORMAL','DRAFT','VERIFY'):
                args,old,suffix=inputs(role)
                wrapper=model.draft if role=='DRAFT' else model.target
                physical[:,:pages].copy_(initial);wrapper.register_input(**args)
                expected=wrapper.eager_runner(**args)[:batch*(k+1 if role=='VERIFY' else 1)].clone()
                expected_suffix=physical.index_select(1,suffix).clone()
                if not torch.equal(physical.index_select(1,old),initial.index_select(1,old)):
                    raise AssertionError('Eager role wrote committed prefix')
                physical[:,:pages].copy_(initial)
                # Target verification must overwrite every layer's poisoned proposed suffix.
                if role=='VERIFY':physical[:,suffix]=float('nan')
                model.set_request_roles([role]*batch);model.register_input(**args)
                got=model(**args)[:expected.shape[0]].clone()
                error=compare(got,expected)
                if not torch.equal(physical.index_select(1,old),initial.index_select(1,old)):
                    raise AssertionError('Graph role wrote committed prefix')
                suffix_error=compare(physical.index_select(1,suffix),expected_suffix)
                checks.append(dict(phase=metadata_phase,role=role,graph_eager=error,suffix_graph_eager=suffix_error,
                                   old_prefix_exact=True,poison_overwritten=role=='VERIFY'))
        torch.cuda.synchronize()
    finally:
        physical[:,:pages].copy_(original);torch.cuda.synchronize();kv_pool.phase_idx=phase
    return dict(status='PASS',checks=checks,shared_kv=True,
                tolerances=dict(relative_l2=.01,rtol=.02,atol_rms=.02),
                scope='Local role/replay/prefix/poison smoke only. Not a full emitted-path, accept/reject/EOS/cap or target-law equivalence certificate.')
