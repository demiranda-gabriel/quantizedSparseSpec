"""Compact live selection rows and validate host bounds before native GPU launches.

Native Pillar selection sizes np.empty arrays by the old VERIFY batch even when
the scheduler has filtered retired rows. This adapter derives both kernel grids
from initialized live rows. Cache budgets, selected counts and CUDA kernels are
unchanged. It delegates every other cache operation to the native class.
"""
from __future__ import annotations
import textwrap
import numpy as np
import torch


class SelectionBoundsError(ValueError):pass


def selection_safe_prepare_source(source):
    if '_real_all_kv_indices_host' in source or '_real_all_kv_indices_gpu_ptr' in source:raise ValueError('Selection snapshot patch already present')
    replacements={
        'input_metadata_tensors.pop("all_kv_indices")':
            'input_metadata["_real_all_kv_indices_gpu_ptr"] = input_metadata_tensors.pop("all_kv_indices").data_ptr()',
        'input_metadata.pop("all_kv_indices")':
            'input_metadata["_real_all_kv_indices_host"] = input_metadata.pop("all_kv_indices")',
    }
    for old,new in replacements.items():
        if source.count(old)!=1:raise ValueError('Native selection snapshot patch no longer matches')
        source=source.replace(old,new)
    return textwrap.dedent(source)


def require(value,message):
    if not value:raise SelectionBoundsError(message)


def selection_rows(cache,metadatas,spec_args,previous,requests,pool):
    """Return complete initialized host rows; reject every invalid input before topk.

    idx refers to current pre-retirement request order; prev_idx refers to the
    score-producing VERIFY forward. They remain original indices after compaction.
    Raw selected pointers are checked against live selected-buffer allocations;
    physical KV pages are separately checked against the pool and owning request.
    """
    rows=[];seen=set();seen_previous=set();device=torch.device(pool.device)
    if previous is None:
        require(all(m['num_selected_tokens']==0 for m in metadatas),'Missing previous VERIFY metadata for nonempty selection')
        return rows,0
    types=previous['request_type'];verify_value=2
    old_count=sum(int(t)==verify_value for t in types)
    if not metadatas:return rows,old_count
    if not old_count:
        require(all(m['num_selected_tokens']==0 for m in metadatas),'Non-VERIFY source for nonempty selection')
        return rows,0
    require({'dump_logits','dump_logits_len','verify_kv_indptr','all_kv_len_arr','all_kv_indptr',
        '_real_all_kv_indices_host','_real_all_kv_indices_gpu_ptr'}<=previous.keys(),'Missing ownership/range snapshot for VERIFY selection')
    require({'all_kv_indices_gpu','all_kv_indptr_cpu'}<=spec_args.keys(),'Missing current selection index buffers')
    scores=previous['dump_logits'];indices=spec_args['all_kv_indices_gpu'];ptr=spec_args['all_kv_indptr_cpu']
    host=previous['_real_all_kv_indices_host'];score_starts=previous['verify_kv_indptr'];lengths=previous['all_kv_len_arr']
    require(scores.shape==(cache.NUM_LAYERS,cache.NUM_KV_HEADS,cache.MAX_TOTAL_VERIFY_KV_LEN),'Selection score geometry differs')
    require(scores.dtype==torch.float16 and scores.device==device and scores.is_contiguous(),'Invalid selection score dtype/device/stride')
    require(indices.ndim==1 and indices.dtype==torch.int32 and indices.device==device and indices.is_contiguous(),'Invalid selection KV-index tensor')
    require(indices.data_ptr()==previous['_real_all_kv_indices_gpu_ptr'],'Stale selection KV-index GPU buffer')
    require(len(ptr)==len(requests)+1 and int(ptr[0])==0,'Selection request/index-indptr geometry differs')
    require(list(ptr)==list(previous['all_kv_indptr']),'Current/previous selection index indptr differs')
    require(all(int(a)<=int(b) for a,b in zip(ptr,ptr[1:])),'Nonmonotonic selection KV indptr')
    require(int(ptr[-1])==len(host)==indices.numel(),'Selection host/GPU index extent differs')
    require(len(score_starts)==len(types)==len(lengths),'Selection score metadata geometry differs')
    dump_len=int(previous['dump_logits_len'])
    require(0<dump_len<=scores.shape[-1],'Selection score snapshot extent outside buffer')
    for m in metadatas:
        idx=int(m['idx']);old=int(m['prev_idx']);k=int(m['num_selected_tokens'])
        require(0<=idx<len(requests) and idx not in seen,'Invalid/duplicate current selection request index');seen.add(idx)
        require(old==-1 or 0<=old<len(types),'Invalid previous selection request index')
        if old==-1 or int(types[old])!=verify_value:
            require(k==0,'Cold NORMAL selection has nonzero selected count')
            continue
        require(old not in seen_previous,'Duplicate previous VERIFY selection request');seen_previous.add(old)
        n=int(m['num_effective_kv_len']);start=int(ptr[idx]);val_start=int(score_starts[old]);extent=int(lengths[old])
        require(0<=k<=n,f'Selection ks must satisfy 0<=ks<=in_lens (idx={idx},k={k},n={n})')
        require(k<cache.MAX_LEN_SELECTED_KV_CACHE,'Selection k exceeds selected-buffer capacity')
        require(0<=n<=int(ptr[idx+1])-start,'Selection effective length exceeds request KV extent')
        require(0<=start<=start+n<=indices.numel(),'Selection index start+length outside index buffer')
        require(0<=val_start and n<=extent and val_start+extent<=dump_len<=scores.shape[-1],
            'Selection score start+length outside VERIFY snapshot')
        request=requests[idx];live=getattr(request,'kv_cache_ptr',None)
        require(live is not None and live.kv_pool is pool,'Selection pointer has no live request/pool owner')
        selected=live.selected_indices_buffer_gpu;address=int(m['ptr'])
        require(selected.device==device and selected.dtype==torch.int32 and selected.is_contiguous(),'Invalid live selected-buffer allocation')
        require(selected.shape==(cache.NUM_LAYERS,cache.NUM_KV_HEADS,cache.MAX_LEN_SELECTED_KV_CACHE),'Live selected-buffer extent differs')
        require(0<address==live.selected_indices_ptr==selected.data_ptr(),'Selection raw pointer differs from live allocation')
        require(int(m['len_kv_indices'])==live.len_kv_cache==len(live.indices),'Selection current KV length differs from live owner')
        pages=list(host[start:start+n]);live_pages=list(live.indices[:n])
        require(pages==live_pages,'Selection physical pages differ from live request prefix')
        require(all(0<=int(p)<pool.capacity for p in pages),'Selection physical KV page outside pool')
        rows.append(dict(idx=idx,prev_idx=old,in_val_start=val_start,in_idx_start=start,in_len=n,k=k,ptr=address,
            observation_id=getattr(request,'real_entry',{}).get('observation_id'),kv_len=live.len_kv_cache))
    return rows,old_count


class SafeSelectionDispatcher:
    def __init__(self,native,scheduler,observer=None):self.native=native;self.scheduler=scheduler;self.observer=observer
    def __getattr__(self,name):return getattr(self.native,name)
    def dispatch_update_selected_indices(self,*,wrappers,selected_indices_metadatas,spec_cache_args,input_metadata,device):
        event=dict(status='checking',metadata_rows=len(selected_indices_metadatas))
        try:
            rows,old_count=selection_rows(self.native,selected_indices_metadatas,spec_cache_args,input_metadata,
                self.scheduler.active_requests,self.scheduler.kv_pool)
            event.update(status='validated_prelaunch',old_verify_count=old_count,live_verify_count=len(rows),
                retired_verify_count=old_count-len(rows),rows=rows)
            if self.observer:self.observer(event)
            if not rows:return
            require(len(wrappers)==2,'Selection requires attention/topk wrappers')
            i32=lambda key:torch.tensor([r[key] for r in rows],device=device,dtype=torch.int32)
            ks=i32('k');pointers=torch.tensor([r['ptr'] for r in rows],device=device,dtype=torch.int64)
            _,out=wrappers[1].run(in_val=input_metadata['dump_logits'],in_idx=spec_cache_args['all_kv_indices_gpu'],
                in_val_start_pos=i32('in_val_start'),in_idx_start_pos=i32('in_idx_start'),in_lens=i32('in_len'),ks=ks,num_requests=len(rows))
            require(out.shape==(len(rows),self.native.NUM_LAYERS,self.native.NUM_KV_HEADS,self.native.MAX_LEN_SELECTED_KV_CACHE),
                'Selection output geometry differs')
            self.native.update_selected_indices_kernel[(self.native.NUM_LAYERS*self.native.NUM_KV_HEADS,len(rows),1)](
                out,ks,pointers,self.native.MAX_LEN_SELECTED_KV_CACHE)
        except BaseException as exc:
            if self.observer:self.observer(dict(event,status='failed',error_type=type(exc).__name__,error=str(exc)))
            raise
