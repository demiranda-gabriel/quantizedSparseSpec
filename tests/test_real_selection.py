"""Actual upstream count regression, live-row compaction and pre-kernel bounds/ownership."""
import array
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest
import torch
from qspec.real_selection import SafeSelectionDispatcher,SelectionBoundsError,selection_rows,selection_safe_prepare_source


class Kernel:
    def __init__(self):self.calls=[]
    def __getitem__(self,grid):
        def launch(*args):self.calls.append((grid,args))
        return launch


class TopK:
    def __init__(self):self.calls=[]
    def run(self,**kw):
        self.calls.append(kw);n=kw['num_requests'];shape=kw['in_val'].shape[:-1]
        out=torch.zeros((n,*shape,6144),dtype=torch.int32)
        for i in range(n):
            k=int(kw['ks'][i]);length=int(kw['in_lens'][i]);vstart=int(kw['in_val_start_pos'][i]);istart=int(kw['in_idx_start_pos'][i])
            if k:
                pos=kw['in_val'][0,0,vstart:vstart+length].topk(k).indices
                out[i,0,0,:k]=kw['in_idx'][istart:istart+length][pos]
        return None,out


def fixture(retired=(3,)):
    lengths=[35,45,52,73,100,170,220,249];before=[n+9 for n in lengths]
    ptr=np.concatenate(([0],np.cumsum(before))).tolist();host=array.array('i',range(ptr[-1]));indices=torch.tensor(host,dtype=torch.int32)
    cache=NS(NUM_LAYERS=1,NUM_KV_HEADS=1,MAX_TOTAL_VERIFY_KV_LEN=512*1024,MAX_LEN_SELECTED_KV_CACHE=6144,update_selected_indices_kernel=Kernel())
    scores=torch.zeros((1,1,512*1024),dtype=torch.float16)
    pool=NS(device='cpu',capacity=ptr[-1]+1000);requests=[];metas=[]
    for i,context in enumerate(lengths):
        R=i+1;live_len=context+R;effective=context-1;k=min(128,live_len)-(R+1)
        selected=torch.zeros((1,1,6144),dtype=torch.int32)
        live=NS(kv_pool=pool,indices=host[ptr[i]:ptr[i]+live_len],len_kv_cache=live_len,
            selected_indices_buffer_gpu=selected,selected_indices_ptr=selected.data_ptr())
        request=NS(kv_cache_ptr=None if i in retired else live,real_entry=dict(observation_id=f'obs{i}'))
        requests.append(request);scores[0,0,ptr[i]:ptr[i+1]]=torch.arange(before[i],dtype=torch.float16)
        if i not in retired:metas.append(dict(idx=i,prev_idx=i,num_selected_tokens=k,num_effective_kv_len=effective,ptr=selected.data_ptr(),len_kv_indices=live_len))
    previous=dict(request_type=[2]*8,verify_kv_indptr=ptr[:-1],dump_logits=scores,dump_logits_len=ptr[-1],
        all_kv_len_arr=before,all_kv_indptr=ptr,_real_all_kv_indices_host=host,_real_all_kv_indices_gpu_ptr=indices.data_ptr())
    args=dict(all_kv_indices_gpu=indices,all_kv_indptr_cpu=ptr)
    return NS(cache=cache,pool=pool,requests=requests,metas=metas,previous=previous,args=args,topk=TopK())


def test_actual_native_dispatch_launches_uninitialized_tail_after_retirement_filter():
    f=fixture();path=Path(__file__).resolve().parents[1]/'third_party/SparseSpec/serve/request/kv_cache_ptr/pillar.py'
    text=path.read_text();cls=next(n for n in ast.parse(text).body if isinstance(n,ast.ClassDef) and n.name=='PillarCachePtr')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='dispatch_update_selected_indices')
    # Poison np.empty deterministically: reproduce the uninitialized row without relying on allocator contents.
    numpy=NS(empty=lambda n,dtype:np.full(n,-777,dtype=dtype),int32=np.int32,int64=np.int64)
    namespace=dict(np=numpy,torch=torch,Request=NS(ReqExecType=NS(VERIFY=NS(value=2))))
    exec(ast.get_source_segment(text,node),namespace)
    captured={}
    def reject(**kw):
        captured.update(kw)
        raise ValueError('Unsafe native launch reproduced')
    with pytest.raises(ValueError,match='reproduced'):
        namespace['dispatch_update_selected_indices'](f.cache,[None,NS(run=reject)],f.metas,f.args,f.previous,'cpu')
    assert captured['num_requests']==8 and len(f.metas)==7
    for key in ('ks','in_lens','in_val_start_pos','in_idx_start_pos'):assert captured[key][-1].item()==-777


def test_live_rows_compact_both_kernel_grids_and_preserve_original_offsets():
    f=fixture();events=[];scheduler=NS(active_requests=f.requests,kv_pool=f.pool)
    adapter=SafeSelectionDispatcher(f.cache,scheduler,events.append)
    adapter.dispatch_update_selected_indices(wrappers=[None,f.topk],selected_indices_metadatas=f.metas,spec_cache_args=f.args,input_metadata=f.previous,device='cpu')
    kw=f.topk.calls[0];assert kw['num_requests']==7 and len(kw['ks'])==7
    rows,old=selection_rows(f.cache,f.metas,f.args,f.previous,f.requests,f.pool)
    assert old==8 and [r['idx'] for r in rows]==[0,1,2,4,5,6,7]
    assert kw['in_idx_start_pos'].tolist()==[f.previous['all_kv_indptr'][i] for i in (0,1,2,4,5,6,7)]
    grid,args=f.cache.update_selected_indices_kernel.calls[0]
    assert grid==(1,7,1) and args[2].tolist()==[m['ptr'] for m in f.metas]
    assert events[0]['old_verify_count']==8 and events[0]['live_verify_count']==7 and events[0]['retired_verify_count']==1


def test_short_unequal_contexts_need_no_budget_or_kernel_change():
    f=fixture(retired=());rows,old=selection_rows(f.cache,f.metas,f.args,f.previous,f.requests,f.pool)
    assert old==len(rows)==8 and all(r['k']<=r['in_len'] for r in rows)
    assert all(r['k']==r['in_len'] for r in rows[:5]) and max(r['in_len'] for r in rows)>128


def test_all_retired_or_empty_cold_selection_launches_nothing():
    f=fixture(retired=range(8));adapter=SafeSelectionDispatcher(f.cache,NS(active_requests=f.requests,kv_pool=f.pool))
    adapter.dispatch_update_selected_indices(wrappers=[None,f.topk],selected_indices_metadatas=[],spec_cache_args=f.args,input_metadata=f.previous,device='cpu')
    assert not f.topk.calls and not f.cache.update_selected_indices_kernel.calls
    assert selection_rows(f.cache,[],f.args,None,f.requests,f.pool)==([],0)


@pytest.mark.parametrize('mutation',['ks','effective','score_start','index_extent','indptr','raw_pointer','dead_owner','pool_page','prefix_page','stale_gpu','selected_shape','duplicate_previous','missing_snapshot'])
def test_bounds_or_allocation_corruption_fails_before_any_gpu_launch(mutation):
    f=fixture();m=f.metas[0]
    if mutation=='ks':m['num_selected_tokens']=m['num_effective_kv_len']+1
    elif mutation=='effective':m['num_effective_kv_len']=9999
    elif mutation=='score_start':f.previous['verify_kv_indptr'][0]=512*1024
    elif mutation=='index_extent':f.previous['_real_all_kv_indices_host']=f.previous['_real_all_kv_indices_host'][:-1]
    elif mutation=='indptr':f.args['all_kv_indptr_cpu'][1]=-1
    elif mutation=='raw_pointer':m['ptr']+=4
    elif mutation=='dead_owner':f.requests[0].kv_cache_ptr=None
    elif mutation=='pool_page':
        f.previous['_real_all_kv_indices_host'][0]=f.pool.capacity;f.requests[0].kv_cache_ptr.indices[0]=f.pool.capacity
    elif mutation=='prefix_page':f.requests[0].kv_cache_ptr.indices[0]=999
    elif mutation=='stale_gpu':f.previous['_real_all_kv_indices_gpu_ptr']+=4
    elif mutation=='selected_shape':f.requests[0].kv_cache_ptr.selected_indices_buffer_gpu=torch.empty((1,1,10),dtype=torch.int32)
    elif mutation=='duplicate_previous':f.metas[1]['prev_idx']=0
    else:f.previous.pop('_real_all_kv_indices_host')
    events=[];adapter=SafeSelectionDispatcher(f.cache,NS(active_requests=f.requests,kv_pool=f.pool),events.append)
    with pytest.raises(SelectionBoundsError):
        adapter.dispatch_update_selected_indices(wrappers=[None,f.topk],selected_indices_metadatas=f.metas,spec_cache_args=f.args,input_metadata=f.previous,device='cpu')
    assert not f.topk.calls and not f.cache.update_selected_indices_kernel.calls and events[-1]['status']=='failed'


def test_source_snapshot_patch_keeps_host_array_and_gpu_identity_without_copying():
    path=Path(__file__).resolve().parents[1]/'third_party/SparseSpec/serve/scheduler/spec_scheduler.py'
    text=path.read_text();patched=selection_safe_prepare_source(text);compile(patched,'<checked native selection snapshot>','exec')
    assert '_real_all_kv_indices_host' in patched and '_real_all_kv_indices_gpu_ptr' in patched
    with pytest.raises(ValueError):selection_safe_prepare_source(patched)
