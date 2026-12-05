"""Live held-state NORMAL/VERIFY comparisons. Descriptive diagnostic, no gate."""
from __future__ import annotations
import array,hashlib,json,inspect,textwrap
from pathlib import Path
import numpy as np
import torch
from qspec.generation import atomic_json
from qspec_archive.native_gate2 import executor
from qspec.real_trace import ProbabilitySnapshot,save_trace
from qspec.spec import warp_probs
from qspec.w4_overlay import digest
from qspec_archive.path_state import Budget,KVJournal,validate_refs


def strata(iterations,k,steps):
    values=[float(np.median(r['contexts']))-k for r in iterations if r['phase']=='verify']
    if len(values)<steps:raise ValueError('Source run has fewer VERIFY steps than requested sample')
    cuts=sorted(set(float(x) for x in np.quantile(values,[.25,.5,.75])))
    cuts=[x for x in cuts if min(values)<x<max(values)];n=len(cuts)+1
    return dict(cuts=cuts,quotas=[steps//n+int(i<steps%n) for i in range(n)],source_steps=len(values),source_range=[min(values),max(values)],
        selection='First unseen live integer scenes in each source-derived context quantile stratum; deterministic convenience sample, no CI')


def sparse_metrics(a,b):
    ai,av=a;bi,bv=b;ids=np.union1d(ai,bi);x=np.zeros(len(ids),np.float64);y=x.copy()
    x[np.searchsorted(ids,ai)]=av;y[np.searchsorted(ids,bi)]=bv;delta=np.abs(x-y)
    return dict(bitwise_equal=bool(np.array_equal(ai,bi) and np.array_equal(av.view(np.uint32),bv.view(np.uint32))),
        total_variation=float(delta.sum()*.5),max_probability_error=float(delta.max()))


def copy_state(pool,pages,start):
    if start+len(pages)>pool._physical_mem_cpu.shape[0]:raise MemoryError('Native CPU backing cannot hold before/after state')
    for lo in range(0,len(pages),256):
        hi=min(len(pages),lo+256);idx=torch.tensor(pages[lo:hi],device=pool.device,dtype=torch.long)
        value=pool._physical_mem_gpu.index_select(1,idx).transpose(0,1)
        pool._physical_mem_cpu[start+lo:start+hi].copy_(value,non_blocking=False)
    return pool._physical_mem_cpu[start:start+len(pages)]


class ProxyCache:
    def __init__(self,full,past,count):self.full=list(full);self.indices=array.array('i',full[:past]);self.len_kv_cache=past;self.end=past+count
    def allocate_tokens(self,n):
        end=self.len_kv_cache+n
        if end>self.end:raise ValueError('NORMAL proxy writes beyond held query extent')
        self.indices.extend(self.full[self.len_kv_cache:end]);self.len_kv_cache=end


class ProxyRequest:
    def __init__(self,role,full,past,tokens):
        self.status=role;self.token_ids=array.array('i',[0]*past+list(tokens));self.kv_cache_ptr=ProxyCache(full,past,len(tokens))
    @property
    def len_token_ids(self):return len(self.token_ids)
    @property
    def len_kv_cache(self):return self.kv_cache_ptr.len_kv_cache
    @property
    def len_loading_kv_cache(self):return len(self.kv_cache_ptr.indices)


class LiveDiagnostic:
    def __init__(self,plan,out,attempt):
        self.plan=plan;self.out=Path(out);self.attempt=attempt;self.cases=[];self.seen=set();self.counts=[0]*len(plan['strata']['quotas']);self.ordinal=0
        checked_states=set()
        for p in sorted((self.out/'cases').glob('*/result.json')):
            r=json.loads(p.read_text())
            if r['fingerprint']!=plan['fingerprint']:raise ValueError('Mixed path diagnostic checkpoint')
            for path,sha in r['artifacts'].items():
                if digest(p.parent/path)!=sha:raise ValueError('Changed path diagnostic evidence')
            checked_states=validate_refs(r['kv_states'],checked_states)
            self.cases.append(r);self.seen.add(r['scene_key']);self.counts[r['stratum']]+=1
        self.budget=Budget(self.out,plan['storage_bytes']);self.journal=KVJournal(self.out/'kv_journal',self.budget,plan['state_capacity'])
    def bucket(self,contexts):return int(np.searchsorted(self.plan['strata']['cuts'],float(np.median(contexts)),side='right'))
    def want(self,contexts):return self.counts[self.bucket(contexts)]<self.plan['strata']['quotas'][self.bucket(contexts)]
    @property
    def complete(self):return self.counts==self.plan['strata']['quotas']
    def check(self,engine):
        from serve.request.request import Request
        from serve.scheduler.spec_scheduler import SpecScheduler
        torch.cuda.synchronize();self.ordinal+=1
        meta,tensors=engine._diag_inputs;pool=engine.kv_pool;group=list(engine.scheduler.active_requests);B=engine.batch;Q=engine.k+1
        if not 1<=B<=32 or len(group)!=B:raise ValueError('Held-state diagnostic requires a complete supported batch')
        ids=tensors['token_ids'].cpu().tolist();past=list(map(int,meta['pos_offsets']));full=[list(r.kv_cache_ptr.indices) for r in group]
        if len(ids)!=B*Q or any(len(p)!=n+Q for p,n in zip(full,past)):raise ValueError('Actual VERIFY input/cache extents differ')
        pages=[p for row in full for p in row]
        if len(set(pages))!=len(pages) or tensors['kv_indices'].cpu().tolist()!=pages:raise ValueError('Actual VERIFY page ownership differs')
        if 2*len(pages)>pool._physical_mem_cpu.shape[0]:raise MemoryError('Insufficient native CPU backing for complete held-state check')
        histories=[list(r.token_ids[:n]) for r,n in zip(group,past)]
        if any(t<0 or t>=engine.model.target.model.config.vocab_size for row in histories for t in row):raise ValueError('Unresolved actual prefix token')
        scene=dict(ids=[r.real_entry['observation_id'] for r in group],past=past,history_ids=histories,query_ids=ids,phase=engine._diag_phase)
        if getattr(engine,'alternate_budget',False):
            scene['draft_budget_ratio']=[r.real_draft_budget for r in group]
            scene['round_index']=[r.real_round_index for r in group]
            scene['slot']=[r.real_entry['slot'] for r in group]
        key=hashlib.sha256(json.dumps(scene,sort_keys=True).encode()).hexdigest()
        if key in self.seen:return
        b=self.bucket(past)
        if self.counts[b]>=self.plan['strata']['quotas'][b]:return
        directory=self.out/'cases'/f'case{len(self.cases):05d}';directory.mkdir(parents=True,exist_ok=True)
        if hasattr(pool,'_free_cpu') and len(pool._free_cpu)!=pool._physical_mem_cpu.shape[0]:raise ValueError('CPU backing is in use by native offloading')
        before=copy_state(pool,pages,0);N=len(pages)
        # A small suffix clone suffices for restoration; the full before/after
        # byte comparison below proves that earlier state did not change.
        suffix=[p for row,n in zip(full,past) for p in row[n:]];suffix_index=torch.tensor(suffix,device=pool.device,dtype=torch.long)
        saved_suffix=pool._physical_mem_gpu.index_select(1,suffix_index).clone()
        actual_raw=engine._diag_raw
        if actual_raw.dtype!=torch.bfloat16:raise ValueError('Unexpected raw target dtype')
        actual=engine.last_probs[:B*Q].detach().clone()
        warp={k:engine.workload['sampling'][k] for k in ('temperature','top_k','top_p')}
        if not torch.equal(warp_probs(actual_raw[:B*Q],**warp),actual):raise ValueError('Actual raw/probability mapping differs')
        actual_rows=ProbabilitySnapshot(actual).materialize();raws={'verify':actual_raw[:B*Q].detach().cpu().view(torch.uint16).numpy().copy()}
        scores={};paths={};old_phase=pool.phase_idx
        snapshot=engine.last_metadata['dump_logits'][...,:meta['dump_logits_len']]
        saved_snapshot=snapshot.clone();roles=[r.status for r in group]
        scheduler=SpecScheduler(pool,engine.model,**dict(engine.args,async_cpu=False));scheduler.is_request_complete=lambda *a,**kw:False
        def normal(offset,count):
            pool._physical_mem_gpu.index_copy_(1,suffix_index,saved_suffix);pool.phase_idx=engine._diag_phase
            scheduler.active_requests=[ProxyRequest(Request.ReqExecType.NORMAL,p,n+offset,ids[i*Q+offset:i*Q+offset+count]) for i,(p,n) in enumerate(zip(full,past))]
            scheduler._args['chunk_size']=count;metadata,inputs=scheduler.prepare_forward_inputs()
            expected=[p[:n+offset+count] for p,n in zip(full,past)]
            if inputs['kv_indices'].cpu().tolist()!=[p for row in expected for p in row]:raise ValueError('NORMAL comparison reads different held prefix pages')
            engine.model._selected=None;engine.model.set_request_roles([r.status for r in scheduler.active_requests]);engine.model.register_input(**inputs)
            if engine.model._registered is not engine.model.target:raise ValueError('NORMAL comparison selected draft weights')
            logits=engine.model(**inputs);M=B*count
            path=dict(executor(M,engine.model.target.captured_bsz.tolist()),phase=pool.phase,role='NORMAL',query_offset=offset)
            probability=warp_probs(logits[:M],**warp)
            return ProbabilitySnapshot(probability).materialize(),logits[:M].detach().cpu().view(torch.uint16).numpy().copy(),path
        try:
            rows,raw,path=normal(0,Q);scores['normal_matched']=rows;raws['normal_matched']=raw;paths['normal_matched']=[path]
            rows=[None]*(B*Q);raw=np.empty_like(raws['verify']);path_list=[]
            for q in range(Q):
                current,bits,path=normal(q,1);path_list.append(path)
                for i in range(B):rows[i*Q+q]=current[i];raw[i*Q+q]=bits[i]
            scores['normal_single']=rows;raws['normal_single']=raw;paths['normal_single']=path_list
        finally:
            pool._physical_mem_gpu.index_copy_(1,suffix_index,saved_suffix);pool.phase_idx=old_phase;torch.cuda.synchronize()
        after=copy_state(pool,pages,N)
        if not torch.equal(before.view(torch.uint16),after.view(torch.uint16)):raise ValueError('Held actual KV changed during comparisons')
        if not torch.equal(snapshot.view(torch.int16),saved_snapshot.view(torch.int16)):raise ValueError('Pending native attention-score snapshot changed')
        if [r.status for r in group]!=roles or pool.phase_idx!=old_phase:raise ValueError('Live role/phase changed during diagnostic')
        if not torch.equal(engine.last_probs[:B*Q],actual):raise ValueError('Pending live probabilities changed during diagnostic')
        state_refs=[];start=0
        if len(self.cases)<self.plan.get('journal_steps',float('inf')):
            journal_dir=self.out/'kv_journal'/directory.name;journal_dir.mkdir(exist_ok=True)
            bits=before.view(torch.uint16).numpy()
            for i,(r,p) in enumerate(zip(group,full)):
                n=len(p);state_refs.append(self.journal.put(f'{self.attempt}:{r.real_entry["observation_id"]}',bits[start:start+n],journal_dir,f'row{i}'));start+=n
        row_metrics=[]
        for kind,rows in scores.items():
            for i,(a,reference) in enumerate(zip(actual_rows,rows)):
                metric=sparse_metrics(a,reference);row_metrics.append(dict(comparison=kind,row=i,request=i//Q,query=i%Q,
                    raw_bitwise_equal=bool(np.array_equal(raws['verify'][i],raws[kind][i])),**metric))
        artifacts=[]
        for kind,rows in dict(verify=actual_rows,**scores).items():
            path=directory/(kind+'_supports.npz');self.budget.reserve(sum(a.nbytes+b.nbytes for a,b in rows)+65536);save_trace(path,rows);artifacts.append(path)
        aliases={};unique={'verify':raws['verify']}
        for kind in scores:
            if np.array_equal(raws[kind],raws['verify']):aliases[kind]='verify'
            else:unique[kind]=raws[kind]
        # Every unequal row has its complete raw vectors, not just top-k logits.
        path=directory/'raw_bfloat16_bits.npz';self.budget.npz(path,**unique);artifacts.append(path)
        case=dict(fingerprint=self.plan['fingerprint'],scene_key=key,stratum=b,attempt=self.attempt,candidate_ordinal=self.ordinal,
            verify_ordinal=getattr(engine,'_diag_verify_ordinal',self.ordinal),scene=scene,
            verify_path=dict(executor(B*Q,engine.model.target.captured_bsz.tolist()),phase=engine._diag_phase,role='VERIFY'),normal_paths=paths,
            actual_prefix_and_pages_held=True,full_KV_before_after_bitwise_equal=True,pending_snapshot_bitwise_equal=True,
            live_roles_phase_probabilities_unchanged=True,physical_pages=full,kv_states=state_refs,
            raw_dtype='BF16 uint16 bits',raw_aliases=aliases,rows=row_metrics,
            artifacts={p.name:digest(p) for p in artifacts},scope='Live diagnostic trajectory; not a replay certificate for the earlier source run; no gate verdict')
        self.budget.json(directory/'result.json',case);self.cases.append(case);self.seen.add(key);self.counts[b]+=1
        self.budget.json(self.out/'progress.json',dict(sampled_steps=len(self.cases),strata_counts=self.counts,quotas=self.plan['strata']['quotas'],accounted_bytes=self.budget.used))
    def close(self):self.journal.close()


def instrumented_step(original):
    source=textwrap.dedent(inspect.getsource(original))
    replacements=[
        ("metadata,tensors=self.prof.call('prepare_inputs',scheduler.prepare_forward_inputs);ids=probs=None",
         "if self._diag_selected:self._diag_inputs=(metadata,tensors);self._diag_phase=self.kv_pool.phase"),
        ("logits=self.prof.call('model_forward',self.model,gpu=True,**tensors)",
         "if self._diag_selected:self._diag_raw=logits.detach().clone()")]
    for old,new in replacements:
        if source.count(old)!=1:raise ValueError('Frozen live step adapter no longer matches')
        line=next(line for line in source.splitlines() if old in line)
        indent=line[:len(line)-len(line.lstrip())]
        source=source.replace(old,old+'\n'+indent+new)
    namespace={};exec(compile(source,'<private actual VERIFY capture>','exec'),original.__globals__,namespace);return namespace['step']
