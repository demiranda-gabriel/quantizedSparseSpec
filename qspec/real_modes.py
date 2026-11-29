"""Separate-v2 timing/profile native async driver with boundary refill and inclusive EOS.

Only the GPU worker constructs this class. No native checkout files are edited.
The steady async device/host ordering follows BaseScheduler.run; full decode
drains lookahead before refill, and speculative refill follows completed STALL.
"""
from __future__ import annotations
import inspect
import math
import textwrap
import time
import torch
from .real_sampling import RequestRNG,commit_round
from .real_workload import RefillPool,trim_commit
from .real_modes_sampling import ModeSampler
from .real_profile import ComponentProfile
from .real_modes_selection import ModeSelectionDispatcher
from .real_selection import selection_safe_prepare_source


def alternating_budget(slot, completed_rounds):
    """After a verified round, select the fraction for the following draft."""
    return (.05, .20)[(slot + completed_rounds) % 2]


REFILL_PER_EVENT='prefill_query_cap_shared_by_admitted_requests_per_event'


def refill_chunk(prefill_cap,admitted):
    """Prefill tokens per admitted request per step when one refill event shares the whole query budget."""
    if type(prefill_cap) is not int or type(admitted) is not int or prefill_cap<1 or admitted<1:raise ValueError('Refill event needs a positive query budget and admission count')
    return max(1,prefill_cap//admitted)


def retirement_safe_source(source):
    old='selected_indices_metadatas=selected_indices_metadatas,'
    new='selected_indices_metadatas=[m for m in selected_indices_metadatas if self.active_requests[m["idx"]] in remaining_requests],'
    if source.count(old)!=1:raise ValueError('Native selected-index retirement patch no longer matches')
    return textwrap.dedent(source.replace(old,new))


def terminal_normal(request,eos_ids,cap):
    """NORMAL only: ignore the pending async dummy, keep the real terminal EOS."""
    if request.status.name!='NORMAL':return False
    tokens=request.token_ids;dummy=bool(tokens and tokens[-1]==-233)
    count=len(tokens)-request.len_input-int(dummy)
    if count<=0:return False
    token=int(tokens[-2 if dummy else -1])
    if token<0:raise ValueError('Unresolved output token in NORMAL completion')
    reason='eos' if token in eos_ids else ('cap' if count>=cap else 'none')
    if count>cap:raise ValueError('NORMAL output overshot cap')
    if reason!='none':
        if dummy:del tokens[-1:]
        request.real_finish=reason
        return True
    return False


class ModeEngine:
    def __init__(self,model,kv_pool,workload,arm,batch,k,args,max_seconds,selection_sink=None,*,timing_only=False,profile_components=False,stage_rows=False,parallel_cdf=False,fold_stall=False,alternate_budget=False,refill_chunk_per_event=False):
        self.alternate_budget=alternate_budget
        # Opt-in fair request loading: a refill event shares the batch's prefill query budget among the
        # requests it actually admits (as the adaptive engine does), for every arm including the base.
        self.refill_chunk_per_event=refill_chunk_per_event;self.refill_events=[]
        if alternate_budget and arm not in ('bf16_sparse','w4_sparse'):
            raise ValueError('A per-request sparse budget requires sparse draft attention')
        self.stage_rows=stage_rows;self.parallel_cdf=parallel_cdf;self.fold_stall=fold_stall
        self.timing_only=timing_only;self.prof=ComponentProfile(profile_components)
        from serve.request.request import Request
        from serve.scheduler.scheduler import BaseScheduler,stream_forward
        from serve.scheduler.spec_scheduler import SpecScheduler
        self.Request=Request;self.stream=stream_forward;self.model=model;self.kv_pool=kv_pool
        self.workload=workload;self.arm=arm;self.batch=batch;self.k=k;self.max_seconds=max_seconds
        self.pool=RefillPool(workload['entries'],batch);self.completed=[];self.rounds=[];self.iterations=[];self.serial=0
        self.selection_sink=selection_sink;self.selection_trace=[];self.selection_checks=0
        self.eos_ids=set(workload['eos_ids']);self.cap=workload['sampling']['max_new_tokens']
        self.warp={n:workload['sampling'][n] for n in ('temperature','top_k','top_p')}
        self.args=dict(args,eos_token_id=list(self.eos_ids),temperature=self.warp['temperature'],async_cpu=True,
                       batch_policy='naive',max_batch_size=batch)
        self.prefill_cap=self.args['chunk_size']*batch
        self.sampler=ModeSampler(self);engine=self
        # Preserve native update/scatter/gather/state transitions, filtering selected pointers
        # for requests retired in that same update before the GPU pointer dispatch.
        update_globals=dict(SpecScheduler.update_requests.__globals__)
        if self.prof.enabled:
            native_cache=update_globals['FullCachePtr'];prof=self.prof
            class ProfileCacheOps:
                def __getattr__(self,name):
                    value=getattr(native_cache,name)
                    if name in ('scatter_token_probs','gather_token_probs','copy_token_probs'):
                        return lambda *a,**kw:prof.call(name,value,*a,gpu=True,**kw)
                    return value
            update_globals['FullCachePtr']=ProfileCacheOps()
        namespace={};exec(compile(retirement_safe_source(inspect.getsource(SpecScheduler.update_requests)),
            '<P2.9 live selected-pointer update>','exec'),update_globals,namespace)
        safe_update=namespace['update_requests']
        prepared={};exec(compile(selection_safe_prepare_source(inspect.getsource(SpecScheduler.prepare_forward_inputs)),
            '<P2.9 selection ownership snapshot>','exec'),SpecScheduler.prepare_forward_inputs.__globals__,prepared)
        original_verify=SpecScheduler.verify_outputs
        class RealBase(BaseScheduler):
            def is_request_complete(self,request,check_idx=-1):return terminal_normal(request,engine.eos_ids,engine.cap)
        class RealSpec(SpecScheduler):
            update_requests=safe_update
            prepare_forward_inputs=prepared['prepare_forward_inputs']
            def is_request_complete(self,request,check_idx=-1):
                if request.status.name=='NORMAL':return terminal_normal(request,engine.eos_ids,engine.cap)
                if request.status.name=='STALL' or (not self.async_on and request.status.name=='VERIFY'):
                    return request.real_finish!='none'
                return False
            def verify_outputs(self,request,output_token_ids,**kwargs):
                k=request.len_draft_probs;before=len(request.real_committed);kv_before=request.len_kv_cache
                result=commit_round(request.token_ids[-k:],[int(t) for t in output_token_ids],request.real_first_reject,
                    eos_ids=engine.eos_ids,remaining=engine.cap-before)
                snap,start,end=request.real_verify
                if end-start!=k+1:raise RuntimeError('Target support row geometry mismatch')
                rows=snap.materialize()[start:start+len(result.appended)]
                engine.append(request,result.appended,rows)
                request.real_finish=result.terminal_reason
                if engine.alternate_budget:
                    next_ratio=alternating_budget(request.real_entry['slot'],request.real_round_index)
                    kwargs['budget_ratio']=next_ratio
                metadata=original_verify(self,request,result.appended,**kwargs)
                if request.len_kv_cache!=request.len_token_ids-1:raise RuntimeError('Speculative pending-token invariant failed')
                if request.len_kv_cache!=kv_before-(k+1-len(result.appended)):raise RuntimeError('Speculative rollback invariant failed')
                event=dict(observation_id=request.real_entry['observation_id'],before_output=before,
                    after_output=len(request.real_committed),proposed=k,accepted=result.n_accepted,appended=len(result.appended),
                    correction=result.appended_correction,bonus=result.appended_bonus,terminal=result.terminal_reason,
                    first_reject=request.real_first_reject,kv_before=kv_before,kv_after=request.len_kv_cache)
                if engine.alternate_budget:
                    live=min(request.len_kv_cache,max(kwargs['num_min_budget'],math.ceil(next_ratio*request.len_kv_cache)))
                    selected=max(0,live-len(result.appended)-1)
                    if request.kv_cache_ptr.len_loading_indices!=live or metadata['num_selected_tokens']!=selected:
                        raise RuntimeError('Per-request budget differs from native selection metadata')
                    event.update(round_index=request.real_round_index,draft_budget_ratio=request.real_draft_budget,
                                 next_budget_ratio=next_ratio,next_loading_tokens=live,next_selected_tokens=selected)
                    request.real_draft_budget=next_ratio
                    request.real_round_index+=1
                engine.rounds.append(event)
                request.real_q.clear();request.real_proposals.clear();request.real_q_roles.clear();request.real_verify=None
                return metadata
        self.scheduler_class=RealBase if arm=='bf16_full' else RealSpec
        self.scheduler=self.new_scheduler(async_on=True)
        self.reset_pipeline()

    def new_scheduler(self,async_on):
        scheduler=self.scheduler_class(self.kv_pool,self.model,**dict(self.args,async_cpu=async_on))
        scheduler.sampler=self.sampler
        if self.arm!='bf16_full':
            scheduler.rejection_sampler=self.sampler.reject
            scheduler.spec_cache_class=ModeSelectionDispatcher(scheduler.spec_cache_class,scheduler,self.record_selection,timing_only=self.timing_only,prof=self.prof)
        return scheduler

    def record_selection(self,event):
        event=dict(event,completed_requests=len(self.completed),committed_request_rounds=len(self.rounds),iteration=len(self.iterations))
        if event.get('live_verify_count',0)>0 and event['status']=='validated_prelaunch':self.selection_checks+=1
        self.selection_trace.append(event);self.selection_trace=self.selection_trace[-32:]
        if self.selection_sink and (event['status']=='failed' or event.get('retired_verify_count',0)>0 or
                (event.get('live_verify_count',0)>0 and self.selection_checks<=4)):
            self.selection_sink(dict(selection_checks=self.selection_checks,last_events=self.selection_trace))

    def reset_pipeline(self):self.last_ids=None;self.last_probs=None;self.last_metadata=None;self.snapshot_barrier=None

    def deadline(self):
        if time.perf_counter()-self.started>self.max_seconds:raise TimeoutError('Real arm time budget; partial cohort not publishable')

    def guard(self,scheduler):
        needed=0;draft=0;verify=0
        chunk=scheduler._args['chunk_size'] if getattr(self,'refill_chunk_per_event',False) else self.args['chunk_size']
        for r in scheduler.active_requests:
            role=r.status.name
            needed+=1 if role=='VERIFY' else (0 if role=='STALL' else min(r.len_token_ids-r.len_kv_cache,chunk))
            if role=='DRAFT':draft+=r.len_loading_kv_cache+1
            if role=='VERIFY':verify+=r.len_kv_cache+1
        if needed>=self.kv_pool.num_free_pages:raise MemoryError('Real full batch exhausts matched KV pool; no silent shrink/offload')
        if self.arm!='bf16_full' and (draft>=512*1024 or verify>=512*1024):raise MemoryError('Real workload exceeds gated packed-index capacity')

    def append(self,r,ids,rows):
        ids=[int(t) for t in ids]
        if not ids:return
        if len(ids)!=len(rows):raise RuntimeError('Missing emitted-token target distribution')
        clipped,reason=trim_commit(ids,eos_ids=self.eos_ids,remaining=self.cap-len(r.real_committed))
        if clipped!=ids:raise RuntimeError('Output appended beyond EOS/cap')
        if r.real_finish!='none':raise RuntimeError('Output appended after terminal request')
        r.real_committed.extend(ids)
        if not self.timing_only:r.real_trace.extend(rows)

    def collect_normal(self,requests):
        for r in requests:
            if r.status.name!='NORMAL':
                # Bootstrap may just have converted a completed prefill to DRAFT.
                if not (r.status.name=='DRAFT' and not r.real_committed):continue
            tokens=list(r.token_ids[r.len_input:])
            if tokens and tokens[-1]==-233:tokens.pop()
            new=tokens[len(r.real_committed):]
            rows=[]
            for index in range(len(r.real_committed),len(tokens)):
                snap,row=r.real_targets.pop(index);rows.append(snap.materialize()[row])
            # Native NORMAL completion sets finish before collection; allow this final append.
            finish=r.real_finish;r.real_finish='none'
            self.append(r,new,rows);r.real_finish=finish

    def retired(self,requests):
        for r in requests:
            if r.real_finish not in ('eos','cap') or not r.real_committed:raise RuntimeError('Invalid request retirement')
            entry=self.pool.retire(r.real_entry['slot'])
            if entry!=r.real_entry:raise RuntimeError('Refill pool/request identity mismatch')
            self.completed.append(r)
            r.real_targets.clear();r.real_q.clear();r.real_proposals.clear();r.real_q_roles.clear();r.real_verify=None

    def step(self,scheduler,prefill=False):
        self.prof.begin()
        self.deadline();self.prof.call('cheap_capacity_guards',self.guard,scheduler)
        active=list(scheduler.active_requests)
        roles={r.status.name for r in active}
        if len(roles)!=1:raise RuntimeError('Mixed weight roles in aligned real step')
        phase=next(iter(roles));entered=time.perf_counter()
        row=dict(phase='prefill' if prefill else phase.lower(),batch=len(active),contexts=[r.len_kv_cache for r in active])
        metadata,tensors=self.prof.call('prepare_inputs',scheduler.prepare_forward_inputs);ids=probs=None
        if metadata is not None:
            # A role is freshly selected for every call. Never inherit the previous selection.
            if self.model._registered is not None:raise RuntimeError('Outstanding model registration at real step')
            self.model._selected=None
            self.model.set_request_roles([r.status for r in active]);selected=self.model._selected
            self.prof.call('model_register',self.model.register_input,**tensors)
            self.sampler.prepare(scheduler,metadata,selected)
            if scheduler.async_on:
                if self.last_ids is not None:
                    # This native method uses both control and forward streams;
                    # a single current-stream event pair would mismeasure it.
                    self.prof.call('metadata_device_multistream_enqueue',scheduler.update_metadata_device,metadata,tensors,self.last_ids,execute_stream=self.stream,control_stream=torch.cuda.current_stream())
                self.prof.call('forward_stream_wait',self.stream.synchronize);self.stream.wait_stream(torch.cuda.current_stream())
                if getattr(self,'stage_rows',False):
                    for tensor in tensors.values():
                        if isinstance(tensor,torch.Tensor) and tensor.is_cuda:tensor.record_stream(self.stream)
            with torch.cuda.stream(self.stream if scheduler.async_on else torch.cuda.current_stream()):
                logits=self.prof.call('model_forward',self.model,gpu=True,**tensors)
                ids,probs=self.sampler(logits=logits,sampling_metadata=scheduler.sampling_metadata,clip_length=tensors['token_ids'].shape[0])
                ids=ids.to(torch.int32);del logits
                if self.snapshot_barrier is not None:self.snapshot_barrier.wait()
                metadata.update(self.prof.call('intrinsic_score_snapshot',self.kv_pool.output_snapshot,metadata,gpu=True))
            if scheduler.async_on and self.last_ids is not None:self.prof.call('metadata_host',scheduler.update_metadata_host,metadata,tensors,self.last_ids)
        else:self.prof.call('forward_stream_wait',self.stream.synchronize)
        newly=self.finish_iteration(scheduler,active,row,entered,metadata,ids,probs)
        if phase=='VERIFY' and scheduler.async_on and getattr(self,'fold_stall',False):
            if newly or not all(r.status.name=='STALL' for r in active):raise RuntimeError('Expected aligned VERIFY to STALL transition')
            self.prof.begin();self.deadline();self.prof.call('cheap_capacity_guards',self.guard,scheduler)
            entered=time.perf_counter()
            row=dict(phase='stall',batch=len(active),contexts=[r.len_kv_cache for r in active])
            self.prof.call('forward_stream_wait',self.stream.synchronize)
            newly=self.finish_iteration(scheduler,active,row,entered,None,None,None)
        return newly

    def finish_iteration(self,scheduler,active,row,entered,metadata,ids,probs):
        if scheduler.async_on and getattr(self,'stage_rows',False):
            for tensor in (self.last_ids,self.last_probs):
                if tensor is not None and tensor.is_cuda:tensor.record_stream(torch.cuda.current_stream())
        newly=self.prof.call('update_requests',scheduler.update_requests,metadata['token_indptr'] if metadata is not None else None,
            self.last_ids if scheduler.async_on else ids,self.last_probs if scheduler.async_on else probs,
            self.last_metadata if scheduler.async_on else metadata)
        self.prof.call('collect_normal',self.collect_normal,active);self.prof.call('retire',self.retired,newly)
        self.last_ids=ids;self.last_probs=probs;self.last_metadata=metadata
        self.snapshot_barrier=torch.cuda.current_stream().record_event();self.kv_pool.step()
        row['wall_seconds']=time.perf_counter()-entered;self.prof.end(row);self.iterations.append(row)
        return newly

    def drain_full(self):
        """Resolve one outstanding lookahead without launching another decode forward."""
        self.stream.synchronize()
        active=list(self.scheduler.active_requests)
        if self.last_ids is not None and active:
            self.scheduler.update_metadata_host(None,None,self.last_ids)
            self.collect_normal(active)
            newly=[]
            for r in active:
                if terminal_normal(r,self.eos_ids,self.cap):r.retire();newly.append(r)
            self.scheduler.active_requests=[r for r in active if r not in newly];self.retired(newly)
        self.reset_pipeline()

    def make_request(self,slot):
        entry=self.pool.fill(slot);r=self.Request(entry['prompt_token_ids'],self.cap)
        r.request_id=self.serial;self.serial+=1;r.real_entry=entry;r.real_rng=RequestRNG(entry['seed'])
        if self.alternate_budget:
            r.real_round_index=0
            r.real_draft_budget=None  # Native prefill bootstraps with the entire prefix.
        r.real_finish='none';r.real_committed=[];r.real_trace=[];r.real_targets={};r.real_q=[];r.real_proposals=[];r.real_q_roles=[];r.real_verify=None
        r.attach_kv_pool(self.kv_pool)
        return r

    def refill(self):
        # Reuse physical pages only after all previous forward/selection work is finished.
        torch.cuda.synchronize();self.reset_pipeline()
        ready=list(self.scheduler.active_requests);attempts=0
        while len(ready)<self.batch and not self.pool.done:
            slots=sorted(set(range(self.batch))-set(self.pool.active));boot=self.new_scheduler(async_on=False)
            if self.refill_chunk_per_event:
                boot._args['chunk_size']=refill_chunk(self.prefill_cap,len(slots))
                self.refill_events.append(dict(admitted=len(slots),chunk=boot._args['chunk_size']))
            for slot in slots:
                r=self.make_request(slot);boot.add_request(r)
                if self.arm!='bf16_full':r.cur_spec_idx=0;r.initial_idx=0
            while boot.active_requests:
                self.step(boot,prefill=True)
                remaining=[]
                for r in boot.active_requests:
                    if r.prefilled:
                        if r.len_kv_cache!=r.len_token_ids-1:raise RuntimeError('Prefill pending-token invariant failed')
                        ready.append(r)
                    else:remaining.append(r)
                boot.active_requests=remaining
            attempts+=1
            if attempts>len(self.workload['entries'])+4*self.batch:raise RuntimeError('Immediate-EOS refill made no full-batch progress')
        self.scheduler.active_requests=sorted(ready,key=lambda r:r.real_entry['slot'])
        self.reset_pipeline()

    def run(self):
        torch.cuda.synchronize();self.started=time.perf_counter();self.prof.call('refill',self.refill)
        while not self.pool.done:
            if len(self.scheduler.active_requests)!=self.batch:raise RuntimeError('Cannot sustain requested full real batch')
            newly=self.step(self.scheduler)
            if self.arm=='bf16_full' and newly:
                self.prof.call('drain_full',self.drain_full)
                if not self.pool.done:self.prof.call('refill',self.refill)
            elif self.arm!='bf16_full' and newly:
                if any(r.status.name!='DRAFT' or r.cur_spec_idx!=0 for r in self.scheduler.active_requests):raise RuntimeError('Refill before committed STALL boundary')
                if not self.pool.done:self.prof.call('refill',self.refill)
        if self.arm=='bf16_full':self.prof.call('drain_full',self.drain_full)
        torch.cuda.synchronize();self.elapsed=time.perf_counter()-self.started
        self.profile_summary=self.prof.summary()
        tails=self.scheduler.active_requests
        if any(r.real_entry['scored'] for r in tails):raise RuntimeError('Scored observations censored at end')
        return self.completed,tails
