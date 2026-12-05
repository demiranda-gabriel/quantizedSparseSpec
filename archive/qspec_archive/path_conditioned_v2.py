"""Broader focal coverage of the same live held-state diagnostic; no verdict."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
from qspec_archive.path_conditioned import ProxyCache,ProxyRequest,copy_state,sparse_metrics,instrumented_step
from qspec_archive.path_coverage import Coverage,CompactBudget,ActiveJournal,keep_state
from qspec.real_trace import ProbabilitySnapshot
from qspec.spec import warp_probs
from qspec_archive.native_gate2 import executor
from qspec.w4_overlay import digest
from qspec_archive.path_state import validate_refs

class CoverageDiagnostic:
    def __init__(self,plan,out,attempt):
        self.plan=plan;self.out=Path(out);self.attempt=attempt;self.ordinal=0;self.cases=[];self.seen=set();self.counts=[0,0]
        checked=set()
        for p in sorted((self.out/'cases').glob('*/result.json')):
            case=json.loads(p.read_text())
            if case['fingerprint']!=plan['fingerprint']:raise ValueError('Mixed v2 cases')
            for n,sha in case['artifacts'].items():
                if digest(p.parent/n)!=sha:raise ValueError('Changed v2 artifact')
            checked=validate_refs(case['kv_states'],checked);self.cases.append(case);self.seen.add(case['scene_key']);self.counts[case['stratum']]+=1
        progress=self.out/'coverage.json';saved=json.loads(progress.read_text()) if progress.exists() else {}
        if saved and saved['fingerprint']!=plan['fingerprint']:raise ValueError('Changed v2 coverage')
        self.coverage=Coverage(plan['coverage'],self.cases,saved.get('retired',{}));self.budget=CompactBudget(self.out,plan['storage_bytes'])
        self.journal=ActiveJournal(self.out/'kv_journal',self.budget,plan['state_capacity']);self.selection=None
    @property
    def complete(self):return self.coverage.complete
    def persist(self):self.budget.json(self.out/'coverage.json',dict(fingerprint=self.plan['fingerprint'],retired=self.coverage.retired,coverage=self.coverage.report(),accounted_bytes=self.budget.used))
    def retire(self,r):
        if r.real_entry['scored']:self.coverage.retired[r.real_entry['observation_id']]=dict(attempt=self.attempt,outputs=len(r.real_committed),finish=r.real_finish)
        self.journal.forget(f'{self.attempt}:{r.real_entry["observation_id"]}');self.persist()
    def save_support(self,path,rows):
        counts=[len(a) for a,b in rows]
        self.budget.npz(path,indptr=np.concatenate(([0],np.cumsum(counts,dtype=np.int64))),indices=np.concatenate([a for a,b in rows]),probabilities=np.concatenate([b for a,b in rows]))

    def check(self,engine):
        from serve.request.request import Request
        from serve.scheduler.spec_scheduler import SpecScheduler
        torch.cuda.synchronize();self.ordinal+=1
        meta,tensors=engine._diag_inputs;pool=engine.kv_pool;group=list(engine.scheduler.active_requests);B=engine.batch;Q=engine.k+1
        if engine._diag_phase!=self.selection['assigned_phase']:raise ValueError('Actual VERIFY phase differs from assigned phase')
        if B!=8 or len(group)!=B:raise ValueError('Held-state diagnostic requires eight live rows')
        ids=tensors['token_ids'].cpu().tolist();past=list(map(int,meta['pos_offsets']));full=[list(r.kv_cache_ptr.indices) for r in group]
        if len(ids)!=B*Q or any(len(p)!=n+Q for p,n in zip(full,past)):raise ValueError('Actual VERIFY input/cache extents differ')
        pages=[p for row in full for p in row]
        if len(set(pages))!=len(pages) or tensors['kv_indices'].cpu().tolist()!=pages:raise ValueError('Actual VERIFY page ownership differs')
        if 2*len(pages)>pool._physical_mem_cpu.shape[0]:raise MemoryError('Insufficient native CPU backing for complete held-state check')
        histories=[list(r.token_ids[:n]) for r,n in zip(group,past)]
        if any(t<0 or t>=engine.model.target.model.config.vocab_size for row in histories for t in row):raise ValueError('Unresolved actual prefix token')
        scene=dict(ids=[r.real_entry['observation_id'] for r in group],past=past,history_ids=histories,query_ids=ids,phase=engine._diag_phase)
        key=hashlib.sha256(json.dumps(scene,sort_keys=True).encode()).hexdigest()
        if key in self.seen:return
        b=0 if self.selection['kind']=='scored' else 1
        if group[self.selection['request']].real_entry['observation_id']!=self.selection['observation_id']:raise ValueError('Focal request moved')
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
        def normal(offset,count,*,query_ids=None,verify=False):
            pool._physical_mem_gpu.index_copy_(1,suffix_index,saved_suffix);pool.phase_idx=engine._diag_phase
            chosen=ids if query_ids is None else query_ids
            scheduler.active_requests=[]
            for i,(p,n) in enumerate(zip(full,past)):
                request=ProxyRequest(Request.ReqExecType.NORMAL,p,n+offset,chosen[i*Q+offset:i*Q+offset+count])
                if verify:
                    request.status=Request.ReqExecType.VERIFY;request.initial_idx=0
                    request.kv_cache_ptr=ProxyCache(p,n+Q-1,1);request.len_draft_probs=Q-1
                scheduler.active_requests.append(request)
            scheduler._args['chunk_size']=count;metadata,inputs=scheduler.prepare_forward_inputs()
            expected=[p[:n+offset+count] for p,n in zip(full,past)]
            if inputs['kv_indices'].cpu().tolist()!=[p for row in expected for p in row]:raise ValueError('NORMAL comparison reads different held prefix pages')
            engine.model._selected=None;engine.model.set_request_roles([r.status for r in scheduler.active_requests]);engine.model.register_input(**inputs)
            if engine.model._registered is not engine.model.target:raise ValueError('NORMAL comparison selected draft weights')
            logits=engine.model(**inputs);M=B*count
            path=dict(executor(M,engine.model.target.captured_bsz.tolist()),phase=pool.phase,role='VERIFY' if verify else 'NORMAL',query_offset=offset)
            probability=warp_probs(logits[:M],**warp)
            return ProbabilitySnapshot(probability).materialize(),logits[:M].detach().cpu().view(torch.uint16).numpy().copy(),path
        try:
            rows,raw,path=normal(0,Q);scores['normal_matched']=rows;raws['normal_matched']=raw;paths['normal_matched']=[path]
            rows=[None]*(B*Q);raw=np.empty_like(raws['verify']);path_list=[]
            for q in range(Q):
                current,bits,path=normal(q,1);path_list.append(path)
                for i in range(B):rows[i*Q+q]=current[i];raw[i*Q+q]=bits[i]
            scores['normal_single']=rows;raws['normal_single']=raw;paths['normal_single']=path_list
            if self.selection['controls']:
                repeated=[None]*(B*Q);bits_repeat=np.empty_like(raw);repeat_paths=[]
                for q in range(Q):
                    current,bits,path=normal(q,1);repeat_paths.append(path)
                    for i in range(B):repeated[i*Q+q]=current[i];bits_repeat[i*Q+q]=bits[i]
                scores['normal_single_repeat']=repeated;raws['normal_single_repeat']=bits_repeat;paths['normal_single_repeat']=repeat_paths
                protected=Q//2;future=list(ids)
                for i in range(B):
                    for q in range(protected,Q):future[i*Q+q]=(future[i*Q+q]+1)%engine.model.target.model.config.vocab_size
                rows,raw,path=normal(0,Q,query_ids=future,verify=True)
                scores['future_verify']=rows;raws['future_verify']=raw;paths['future_verify']=[path]
                protected_pages=[p[n+q] for p,n in zip(full,past) for q in range(protected)]
                current=pool._physical_mem_gpu.index_select(1,torch.tensor(protected_pages,device=pool.device,dtype=torch.long)).transpose(0,1).cpu().view(torch.uint16)
                offsets=np.cumsum([0]+[len(p) for p in full]).tolist()
                expected=torch.cat([before[offsets[i]+n:offsets[i]+n+protected] for i,n in enumerate(past)]).view(torch.uint16)
                future_kv=dict(protected_queries=protected,changed_BF16_scalars=int((current!=expected).sum().item()),bitwise_equal=bool(torch.equal(current,expected)))
        finally:
            pool._physical_mem_gpu.index_copy_(1,suffix_index,saved_suffix);pool.phase_idx=old_phase;torch.cuda.synchronize()
        after=copy_state(pool,pages,N)
        if not torch.equal(before.view(torch.uint16),after.view(torch.uint16)):raise ValueError('Held actual KV changed during comparisons')
        if not torch.equal(snapshot.view(torch.int16),saved_snapshot.view(torch.int16)):raise ValueError('Pending native attention-score snapshot changed')
        if [r.status for r in group]!=roles or pool.phase_idx!=old_phase:raise ValueError('Live role/phase changed during diagnostic')
        if not torch.equal(engine.last_probs[:B*Q],actual):raise ValueError('Pending live probabilities changed during diagnostic')
        row_metrics=[]
        for kind,rows in scores.items():
            reference_rows=scores['normal_single'] if kind=='normal_single_repeat' else actual_rows
            reference_raw=raws['normal_single'] if kind=='normal_single_repeat' else raws['verify']
            for i,(a,reference) in enumerate(zip(reference_rows,rows)):
                if kind=='future_verify' and i%Q>=protected:continue
                metric=sparse_metrics(a,reference);row_metrics.append(dict(comparison=kind,row=i,request=i//Q,query=i%Q,
                    raw_bitwise_equal=bool(np.array_equal(reference_raw[i],raws[kind][i])),**metric))
        retained=keep_state(self.plan['journal_policy'],key,row_metrics) or (self.selection['controls'] and not future_kv['bitwise_equal'])
        state_refs=[]
        if retained:
            state_refs=[];start=0
            journal_dir=self.out/'kv_journal'/directory.name;journal_dir.mkdir(exist_ok=True)
            bits=before.view(torch.uint16).numpy()
            offsets=np.cumsum([0]+[len(p) for p in full]).tolist()
            def store(i):return self.journal.put(f'{self.attempt}:{group[i].real_entry["observation_id"]}',bits[offsets[i]:offsets[i+1]],journal_dir,f'row{i}')
            with ThreadPoolExecutor(max_workers=3) as writers:state_refs=list(writers.map(store,range(B)))
        artifacts=[]
        if self.selection['controls']:
            path=directory/'future_protected_KV_bits.npz';self.budget.npz(path,actual=current.numpy(),reference=expected.numpy());artifacts.append(path)
        for kind,rows in dict(verify=actual_rows,**scores).items():
            path=directory/(kind+'_supports.npz');self.save_support(path,rows);artifacts.append(path)
        aliases={};unique={'verify':raws['verify']}
        for kind in scores:
            if np.array_equal(raws[kind],raws['verify']):aliases[kind]='verify'
            elif kind=='normal_single_repeat' and np.array_equal(raws[kind],raws['normal_single']):aliases[kind]='normal_single'
            else:unique[kind]=raws[kind]
        # Every unequal row has its complete raw vectors, not just top-k logits.
        path=directory/'raw_bfloat16_bits.npz';self.budget.npz(path,**unique);artifacts.append(path)
        case=dict(coverage=dict(self.selection),comparison_references=dict(normal_matched='verify',normal_single='verify',normal_single_repeat='normal_single',future_verify='verify_protected_queries_only'),journal_retained=retained,future_intervention=dict(protected_queries=protected,query_ids=future,protected_KV=future_kv) if self.selection['controls'] else None,fingerprint=self.plan['fingerprint'],scene_key=key,stratum=b,attempt=self.attempt,candidate_ordinal=self.ordinal,
            verify_ordinal=getattr(engine,'_diag_verify_ordinal',self.ordinal),scene=scene,
            verify_path=dict(executor(B*Q,engine.model.target.captured_bsz.tolist()),phase=engine._diag_phase,role='VERIFY'),normal_paths=paths,
            actual_prefix_and_pages_held=True,full_KV_before_after_bitwise_equal=True,pending_snapshot_bitwise_equal=True,
            live_roles_phase_probabilities_unchanged=True,physical_pages=full,kv_states=state_refs,
            raw_dtype='BF16 uint16 bits',raw_aliases=aliases,rows=row_metrics,
            artifacts={p.name:digest(p) for p in artifacts},scope='Live diagnostic trajectory; not a replay certificate for the earlier source run; no gate verdict')
        self.budget.json(directory/'result.json',case);self.cases.append(case);self.seen.add(key);self.counts[b]+=1
        self.coverage.cases=self.cases;self.persist()
    def close(self):self.journal.close()
