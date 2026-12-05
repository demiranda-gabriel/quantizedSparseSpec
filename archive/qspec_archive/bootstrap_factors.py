"""Private adaptation of the frozen Pillar control for bootstrap factor isolation."""
from __future__ import annotations
import array,copy,inspect,json,textwrap
from collections import deque
from pathlib import Path
import numpy as np
import torch

FACTORS=(('scene_replay',32,'source','auto',False,False),
         ('graph256_only',32,'source','graph256',False,False),
         ('phase0_c32',32,'zero','auto',False,False),
         ('phase0_c32_peers',32,'zero','auto',True,False),
         ('phase0_c16',16,'zero','auto',False,False),
         ('phase0_c16_peers',16,'zero','auto',True,False),
         ('kv_from_fix1',32,'source','auto',False,True))
_ARCHIVES={};_STATE={}


def archive(path):
    path=str(Path(path).resolve())
    if path not in _ARCHIVES:
        with np.load(path) as a:_ARCHIVES[path]=(a['kv'].copy(),a['pages'].copy())
    return _ARCHIVES[path]


def factor_specs(plan,root):
    root=Path(root);result=[]
    for source in (x for x in plan['controls'] if x['source'].endswith('fix2')):
        report=json.loads((root/source['key']/'result.json').read_text())
        maps={}
        for e in report['bootstrap']:
            if e['stage']=='source_bootstrap':
                for r in e['requests']:maps[r['id']]=r['pages']
        flat=[p for row in maps.values() for p in row]
        if len(flat)!=len(set(flat)):raise ValueError('Source bootstrap maps alias requests')
        for name,chunk,phase,executor,rotate,swap in FACTORS:
            spec=copy.deepcopy(source);spec['key']=source['key']+'_'+name;spec['variants']=['normal9','verify9']
            original_rows=copy.deepcopy(spec['bootstrap']['rows'])
            if rotate:
                for row in spec['bootstrap']['rows']:
                    if row['observation_id']!=spec['probe']:row['prompt']=row['prompt'][-1:]+row['prompt'][:-1]
            spec['bootstrap_factor']=dict(name=name,chunk=chunk,phase=phase,executor=executor,rotate_peers=rotate,
                bootstrap_page_maps=maps,canonical_group=source['key'],canonical_root=str(root.resolve()),
                swap_group=source['probe']+'_fix1' if swap else None,original_rows=original_rows)
            lengths={r['observation_id']:len(r['prompt']) for r in spec['bootstrap']['rows']};progress={k:0 for k in lengths}
            expected=[];step=0
            while progress[spec['probe']]<lengths[spec['probe']]:
                active=[r for r in spec['bootstrap']['rows'] if progress[r['observation_id']]<len(r['prompt'])];group=[]
                for row in active:
                    ident=row['observation_id'];n=min(chunk,lengths[ident]-progress[ident]);group.append(dict(id=ident,kv=progress[ident],query_rows=n));progress[ident]+=n
                    if progress[ident]>len(maps[ident]):raise ValueError('Source fixed page map is too short')
                M=sum(r['query_rows'] for r in group);eligible=[b for b in (8,72,256) if b>=M and (b-M)/M<1]
                bank=256 if executor=='graph256' else min(eligible) if eligible else None
                expected.append(dict(group=group,total_query_rows=M,graph_bank=bank,
                    metadata_phase=0 if phase=='zero' else (spec['bootstrap']['initial_phase']+step)%2));step+=1
            spec['bootstrap']['expected_steps']=expected
            spec['scope']='Bootstrap factors only; fixed per-request physical pages, canonical final companion KV/query layout, held probe KV swap or isolated executor/phase/chunk/peer-content factor.'
            result.append(spec)
    return result


def prepare(scheduler,pool,spec,stage,chunk):
    if stage!='source_bootstrap':return scheduler.prepare_forward_inputs()
    factor=spec['bootstrap_factor']
    if factor['phase']=='zero':pool.phase_idx=0
    queue=deque()
    for r in scheduler.active_requests:
        n=min(r.len_token_ids-r.len_kv_cache,chunk);wanted=factor['bootstrap_page_maps'][r.control_id]
        if list(r.kv_cache_ptr.indices)!=wanted[:r.len_kv_cache]:raise ValueError('Bootstrap page prefix differs')
        queue.extend(wanted[r.len_kv_cache:r.len_kv_cache+n])
    original=pool.alloc_page
    def alloc():
        if not queue:raise ValueError('Unexpected bootstrap page allocation')
        page=queue.popleft()
        if page not in pool._free_gpu:raise ValueError('Bootstrap page already owned')
        pool._free_gpu.remove(page);return page
    pool.alloc_page=alloc
    try:meta,tensors=scheduler.prepare_forward_inputs()
    finally:pool.alloc_page=original
    if queue:raise ValueError('Bootstrap fixed allocation was not consumed')
    expected=[p for r in scheduler.active_requests for p in r.kv_cache_ptr.indices]
    if tensors['kv_indices'].cpu().tolist()!=expected:raise ValueError('Bootstrap GPU page descriptors differ from owned pages')
    return meta,tensors


def execute(model,tensors,M,phase,stage,spec,bank):
    if stage=='source_bootstrap' and spec['bootstrap_factor']['executor']=='graph256':
        if M>256 or model._registered is not model.target:raise ValueError('Invalid forced bootstrap executor')
        model._registered=None;return 256,model.target.graph_runners[256][phase](**tensors)
    return bank,model(**tensors)


def capture(pool,probe,spec):
    pages=torch.tensor(list(probe.kv_cache_ptr.indices),device=pool.device,dtype=torch.long)
    _STATE[spec['key']]=pool._physical_mem_gpu.index_select(1,pages).clone()


def restore_companions(pool,group,spec):
    factor=spec['bootstrap_factor'];probe=group[spec['probe_index']]
    idx=torch.tensor(list(probe.kv_cache_ptr.indices),device=pool.device,dtype=torch.long)
    before=_STATE.pop(spec['key'])
    if not torch.equal(before,pool._physical_mem_gpu.index_select(1,idx)):
        raise ValueError('Companion prefill overwrote the probe prefix')
    path=Path(factor['canonical_root'])/factor['canonical_group']/'held_prefix.npz';bits,canonical_pages=archive(path)
    stitched=torch.from_numpy(np.ascontiguousarray(bits)).view(torch.bfloat16).to(pool.device).clone()
    probe_offset=sum(len(r['prefix']) for r in spec['rows'][:spec['probe_index']]);n=len(probe.token_ids)
    stitched[:,probe_offset:probe_offset+n].copy_(before)
    if factor['swap_group']:
        other=json.loads((Path(factor['canonical_root'])/factor['swap_group']/'result.json').read_text())['control']
        i=other['probe_index'];lo=sum(len(r['prefix']) for r in other['rows'][:i]);n=len(other['rows'][i]['prefix'])
        if list(probe.token_ids)!=other['rows'][i]['prefix']:raise ValueError('KV swap probe conditioning prefix differs')
        bits,_=archive(Path(factor['canonical_root'])/factor['swap_group']/'held_prefix.npz')
        value=torch.from_numpy(np.ascontiguousarray(bits[:,lo:lo+n])).view(torch.bfloat16).to(pool.device)
        stitched[:,probe_offset:probe_offset+n].copy_(value)
    old_pages=[p for r in group for p in r.kv_cache_ptr.indices]
    if len(old_pages)!=len(set(old_pages)) or len(set(canonical_pages.tolist()))!=len(canonical_pages):raise ValueError('Aliased final prefix pages')
    pool._free_gpu.update(old_pages)
    if any(int(p) not in pool._free_gpu for p in canonical_pages):raise ValueError('Canonical final page belongs to another request')
    pool._free_gpu.difference_update(canonical_pages.tolist())
    start=0
    for r,row in zip(group,spec['rows']):
        n=len(row['prefix']);r.kv_cache_ptr.indices=array.array('i',canonical_pages[start:start+n].tolist());start+=n
    pages=torch.tensor(canonical_pages.tolist(),device=pool.device,dtype=torch.long)
    pool._physical_mem_gpu.index_copy_(1,pages,stitched)
    if not torch.equal(pool._physical_mem_gpu.index_select(1,pages),stitched):raise ValueError('Canonical final KV restore differs')


def adapted_execute(original):
    """Checked process-local adaptation; the submitted r3 source stays byte-identical."""
    source=textwrap.dedent(inspect.getsource(original))
    replacements=[
        ('meta,tensors=scheduler.prepare_forward_inputs();M=len(meta[\'token_ids\']);phase=pool.phase',
         "meta,tensors=_factor_prepare(scheduler,pool,spec,stage,chunk);M=len(meta['token_ids']);phase=pool.phase"),
        ('logits=model(**tensors)','bank,logits=_factor_execute(model,tensors,M,phase,stage,spec,bank)'),
        ("forward(active,32,stage);pool.step()","forward(active,spec['bootstrap_factor']['chunk'] if stage=='source_bootstrap' else 32,stage);pool.step()"),
        ("expected=spec['bootstrap']['expected_steps'];actual=list(log)","_factor_capture(pool,probe,spec)\n            expected=spec['bootstrap']['expected_steps'];actual=list(log)"),
        ("prefill(group,'companion_prefix')","prefill(group,'companion_prefix')\n            _factor_restore(pool,group,spec)"),
        ("variants=variants,allocation_policy=", "variants=variants,bootstrap_factor_audit=dict(fixed_bootstrap_page_maps=True,descriptor_ownership_checked=True,probe_unchanged_by_companion_prefill=True,canonical_companion_kv_restored=True),allocation_policy=")]
    for old,new in replacements:
        if source.count(old)!=1:raise ValueError('Frozen Pillar adapter no longer matches:'+old)
        source=source.replace(old,new)
    namespace=dict(original.__globals__,_factor_prepare=prepare,_factor_execute=execute,_factor_capture=capture,_factor_restore=restore_companions);local={}
    exec(compile(source,'<private bootstrap-factor Pillar control>','exec'),namespace,local)
    return local['execute_groups']
