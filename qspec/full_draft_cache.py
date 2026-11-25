"""Full-attention DRAFT cache for the real-prompt `w4_full` arm; no native checkout edits.

The native Pillar attention core (`BatchTopKAttention`) has one input transform:
request tag 1 (DRAFT) reads the sparse `flatten_indices`; every other tag reads the
request's complete paged `kv_indices` through `kv_indptr`/`kv_len_arr`. That second
branch is exactly the NORMAL/VERIFY attention path. This installation keeps the Pillar
cache family (same KV pool, same VERIFY kernel, same graph banks and scheduler) and
only changes the DRAFT rows to that full path:

* selection always keeps the whole context (`len_loading_indices == len(indices)`,
  zero selected tokens), so no top-k ever runs and no budget cap applies;
* the kernel tag of every forwarded row is 0, so DRAFT and VERIFY rows attend over
  `kv_indices` with `all_kv_indptr` offsets; no sparse index concatenation;
* VERIFY score rematerialization is skipped, because nothing consumes the dumped
  scores; VERIFY outputs are produced by the same `run_attention` call as before.

The native graph capture tests `kv_cache_class == PillarCachePtr` by identity, so a
subclass would silently lose the Pillar capture metadata. The methods are therefore
installed on the live `PillarCachePtr` class, only inside the dedicated w4_full worker
process (each arm is its own process), before the model, KV pool or graphs exist.
This module imports without CUDA; the native classes are passed in.
"""
from __future__ import annotations
import array

DRAFT_ATTENTION='full_kv_indices'
POLICY=('DRAFT rows use the native BatchTopKAttention full-KV branch (kernel tag 0: kv_indices/all_kv_indptr, '
        'the NORMAL/VERIFY path) with draft weights; no sparse selection, no top-k, no budget; VERIFY score '
        'rematerialization skipped (unused); VERIFY attention call unchanged.')
NORMAL_TAG=0


class FullDraftInvariantError(RuntimeError):pass


def _require(value,message):
    if not value:raise FullDraftInvariantError(message)


def install_full_draft_attention(pillar_cls,request_cls,*,torch_module=None):
    """Install full-context DRAFT attention on `pillar_cls` in place (see module doc)."""
    if torch_module is None:
        import torch as torch_module
    torch=torch_module;Status=request_cls.ReqExecType
    DRAFT,VERIFY,STALL=Status.DRAFT,Status.VERIFY,Status.STALL

    if getattr(pillar_cls,'FULL_DRAFT_ATTENTION',None) is not None:raise RuntimeError('Full-draft attention already installed')
    if getattr(pillar_cls,'_INITIALIZED',0)==1:raise RuntimeError('Install full-draft attention before cache class initialization')

    class FullDraftMethods:
        def get_select_metadata(self,**config):
            num_accepted_tokens=config['num_accepted_tokens']+1
            len_indices=len(self.indices)
            _require(self.page_size==1,'Full-draft cache requires page size 1')
            _require(len_indices==self.len_kv_cache,'Full-draft live index length differs from KV length')
            self.len_loading_indices=len_indices
            self.len_selected_indices_gpu=0
            return {'ptr':self.selected_indices_ptr,'num_selected_tokens':0,
                    'num_effective_kv_len':max(0,len_indices-num_accepted_tokens)}

        @classmethod
        def dispatch_prepare_fwd_metadata(cls,**kwargs):
            input_metadata=kwargs['input_metadata'];input_metadata_tensors=kwargs['input_metadata_tensors']
            active_requests=kwargs['active_requests'];device=kwargs['device']
            all_kv_indptr_host=input_metadata['all_kv_indptr'];kv_len_host=input_metadata['kv_len_arr']
            _require(len(all_kv_indptr_host)==len(active_requests)+1==len(kv_len_host)+1,'Full-draft metadata geometry differs')
            kv_indptr_host=array.array('i',[]);request_type_host=array.array('i',[]);verify_kv_indptr_host=array.array('i',[])
            for idx,request in enumerate(active_requests):
                status=request.status
                if status==DRAFT:
                    ptr=request.kv_cache_ptr
                    _require(ptr.len_selected_indices_gpu==0,'Full-draft request carries sparse selected indices')
                    _require(request.len_loading_kv_cache==len(ptr.indices)==ptr.len_kv_cache,'Full-draft DRAFT row does not load its whole context')
                if status!=STALL:
                    _require(int(kv_len_host[idx])==int(all_kv_indptr_host[idx+1])-int(all_kv_indptr_host[idx]),
                             'Full-draft row KV length differs from its complete index extent')
                request_type_host.append(status.value if status==STALL else NORMAL_TAG)
                kv_indptr_host.append(all_kv_indptr_host[idx])
                verify_kv_indptr_host.append(0)
            kv_indptr_host.append(kv_indptr_host[-1]+active_requests[-1].len_loading_kv_cache)
            additional={'kv_indptr':kv_indptr_host,'verify_kv_indptr':verify_kv_indptr_host,'request_type':request_type_host}
            tensors={key:torch.frombuffer(arr,dtype=torch.int32).to(device,non_blocking=True) for key,arr in additional.items()}
            additional.update(dump_logits_len=0,flatten_indices_len=0)
            tensors.update(kv_indices=input_metadata_tensors['all_kv_indices'],dump_logits_len=0,flatten_indices_len=0,
                           flatten_indices=cls.draft_kv_indices_tensor_buf)
            input_metadata.update(additional);input_metadata_tensors.update(tensors)

        @classmethod
        def dispatch_attn_fwd(cls,wrappers,attn_fwd_metadata,kv_pool,**kwargs):
            assert not kv_pool.vanilla_backend,'vanilla backend not supported'
            layer_idx=kwargs['layer_idx']
            out,_=wrappers[0].run_attention(kwargs['q'],kv_pool._physical_mem_gpu[layer_idx],attn_fwd_metadata['kv_indices'],
                attn_fwd_metadata['flatten_indices'][layer_idx],attn_fwd_metadata['request_type'])
            return out

        @classmethod
        def dispatch_update_selected_indices(cls,wrappers,selected_indices_metadatas,spec_cache_args,input_metadata,device):
            _require(all(int(m['num_selected_tokens'])==0 for m in selected_indices_metadatas),'Full-draft cache received a sparse selection')

    names=('get_select_metadata','dispatch_prepare_fwd_metadata','dispatch_attn_fwd','dispatch_update_selected_indices')
    for name in names:
        if name not in vars(pillar_cls):raise RuntimeError('Native Pillar method layout changed:'+name)
    replaced={name:vars(pillar_cls)[name] for name in names}
    for name in names:setattr(pillar_cls,name,vars(FullDraftMethods)[name])
    pillar_cls.FULL_DRAFT_ATTENTION=DRAFT_ATTENTION
    return dict(draft_attention=DRAFT_ATTENTION,policy=POLICY,replaced_methods=list(names),
                class_name=pillar_cls.__name__),replaced
