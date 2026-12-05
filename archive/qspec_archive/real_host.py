"""Approved host-only paths; original scheduler/math/phase/RNG code stays frozen."""
from __future__ import annotations
import copy
import inspect
import textwrap
from types import MethodType
import torch
from qspec.real_modes import ModeEngine


def bounded_normal_tokens(request):
    end=request.len_token_ids
    if end and request.token_ids[-1]==-233:end-=1
    start=request.len_input+len(request.real_committed)
    if start>end:raise RuntimeError('Committed output exceeds actual NORMAL token extent')
    return list(request.token_ids[start:end]),end-request.len_input


def plan_from_host_source(source):
    old='''    qo_indptr_host = qo_indptr.to(torch.device("cpu"), non_blocking=True)
    kv_indptr_host = kv_indptr.to(torch.device("cpu"), non_blocking=True)
    kv_len_arr_host = kv_len_arr.to(torch.device("cpu"), non_blocking=True)
    torch.cuda.current_stream().synchronize()
'''
    source=textwrap.dedent(source)
    if source.count(old)!=1:raise ValueError('Native planner host-triplet patch no longer matches')
    return source.replace(old,'    qo_indptr_host, kv_indptr_host, kv_len_arr_host = _tinyml_host_triplet(qo_indptr, kv_indptr, kv_len_arr)\n')


def host_triplet(metadata,tensors,gpu_triplet,*,audit=False):
    if metadata is None or tensors is None:raise RuntimeError('Planner has no current prepared host metadata')
    result=[]
    for name,arg in zip(('token_indptr','kv_indptr','kv_len_arr'),gpu_triplet):
        source=tensors[name];arr=metadata[name]
        if arg.ndim!=1 or arg.dtype!=torch.int32 or arg.data_ptr()!=source.data_ptr() or arg.shape!=source.shape or arg.device!=source.device:
            raise RuntimeError('Planner GPU argument is not the current prepared metadata:'+name)
        if len(arr)!=arg.numel():raise RuntimeError('Host/GPU planner metadata extent differs:'+name)
        tensor=torch.frombuffer(arr,dtype=torch.int32)
        if tensor.numel()!=arg.numel():raise RuntimeError('Host planner buffer dtype/extent differs:'+name)
        if audit and not torch.equal(tensor,arg.detach().cpu()):raise RuntimeError('Host/GPU planner metadata values differ:'+name)
        result.append(tensor)
    return tuple(result)


def install_host_planner(wrapper,get_current,*,audit,stats):
    original=wrapper.plan;function=original.__func__
    def triplet(*args):
        metadata,tensors=get_current();return host_triplet(metadata,tensors,args,audit=audit)
    namespace=dict(function.__globals__,_tinyml_host_triplet=triplet);local={}
    exec(compile(plan_from_host_source(inspect.getsource(function)),'<private host-metadata planner>','exec'),namespace,local)
    patched=local['plan']
    def plan(instance,*args,**kwargs):
        if audit:
            original(*args,**kwargs)
            reference=copy.deepcopy(instance._plan_info)
        result=patched(instance,*args,**kwargs);stats['plan_calls']+=1
        if audit:
            value=instance._plan_info
            equal=torch.equal(reference,value) if isinstance(value,torch.Tensor) else reference==value
            if not bool(equal):raise RuntimeError('Host planner changed native plan info')
            stats['audited_calls']+=1
        return result
    wrapper.plan=MethodType(plan,wrapper)


class HostEngine(ModeEngine):
    def __init__(self,*args,audit_host_plan=False,**kwargs):
        self.host_metadata=None;self.host_tensors=None
        self.host_stats=dict(plan_calls=0,audited_calls=0,policy='host_metadata_and_bounded_collection_v1',audit=audit_host_plan)
        super().__init__(*args,**kwargs)
        for wrappers in self.kv_pool._wrappers:
            install_host_planner(wrappers[0],lambda:(self.host_metadata,self.host_tensors),audit=audit_host_plan,stats=self.host_stats)

    def new_scheduler(self,async_on):
        scheduler=super().new_scheduler(async_on);original=scheduler.prepare_forward_inputs
        def prepare():
            metadata,tensors=original();self.host_metadata=metadata;self.host_tensors=tensors
            return metadata,tensors
        scheduler.prepare_forward_inputs=prepare;return scheduler

    def collect_normal(self,requests):
        for r in requests:
            if r.status.name!='NORMAL' and not (r.status.name=='DRAFT' and not r.real_committed):continue
            new,count=bounded_normal_tokens(r);rows=[]
            for index in range(len(r.real_committed),count):
                snap,row=r.real_targets.pop(index);rows.append(snap.materialize()[row])
            finish=r.real_finish;r.real_finish='none'
            self.append(r,new,rows);r.real_finish=finish
