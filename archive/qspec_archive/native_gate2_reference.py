"""Canonical fresh-history reference execution for the unchanged V1 policy."""
from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np
import torch
from qspec.generation import atomic_json
from qspec_archive.native_gate2 import POLICY,executor,sparse_distance
from qspec.real_trace import ProbabilitySnapshot,save_trace
from qspec_archive.real_exactness import validate_trace
from qspec.spec import warp_probs
from qspec.w4_overlay import digest


def run_blocks(plan,unit,out,model,pool,kwargs,*,max_seconds=2100,clock=time.monotonic):
    from serve.request.request import Request
    from serve.scheduler.scheduler import BaseScheduler
    payload=json.loads(Path(unit['payload']).read_text());records=payload['records'];byid={r['entry']['observation_id']:r for r in records}
    cfg=plan['native_plan']['config'];warp={k:cfg['sampling'][k] for k in ('temperature','top_k','top_p')};started=clock();reports=[]
    if model.target.captured_bsz.tolist()!=unit['source_result']['role_graph_banks']['target']:
        raise ValueError('Reference target graph banks differ from source')
    for block in payload['blocks']:
        directory=out/block['key'];directory.mkdir(exist_ok=True);report_path=directory/'result.json'
        if report_path.exists():
            r=json.loads(report_path.read_text())
            if r['fingerprint']!=plan['fingerprint'] or r['key']!=block['key']:raise ValueError('Mixed Gate2 checkpoint')
            for path,sha in r['artifacts'].items():
                if digest(directory/path)!=sha:raise ValueError('Changed Gate2 checkpoint artifact')
            reports.append(r);continue
        if clock()-started+block['decode_steps']*.04+60>max_seconds:return reports,False
        needed=sum(len(r['entry']['prompt_token_ids'])+block['decode_steps']-1 for r in block['records'])
        if needed>=pool.capacity:raise MemoryError('Canonical padded reference block exceeds physical KV pool')
        torch.cuda.synchronize()
        if pool.num_free_pages!=pool.capacity:raise ValueError('Reference block retained KV pages')
        pool._free_gpu=set(range(pool.capacity));pool.phase_idx=block['start_phase']
        scheduler=BaseScheduler(pool,model,**dict(kwargs,async_cpu=False));scheduler.is_request_complete=lambda *a,**kw:False
        requests=[];log=[];traces=[];all_reference=[[] for _ in range(block['real'])];metrics=[]
        for i,row in enumerate(block['records']):
            r=Request(row['entry']['prompt_token_ids'][:-1],None);r.attach_kv_pool(pool);requests.append(r)
            if i<block['real']:
                with np.load(row['target_support_file']) as a:trace={k:a[k] for k in ('indptr','indices','probabilities')}
                validate_trace(trace,row['output_ids'],cfg['shape']['vocab_size']);traces.append(trace)
        def forward(group,chunk,stage):
            scheduler.active_requests=group;scheduler._args['chunk_size']=chunk
            metadata,tensors=scheduler.prepare_forward_inputs();M=len(metadata['token_ids']);phase=pool.phase
            model._selected=None;model.set_request_roles([r.status for r in group]);model.register_input(**tensors)
            if model._registered is not model.target:raise ValueError('Reference selected draft weights')
            path=dict(executor(M,model.target.captured_bsz.tolist()),phase=phase,role='NORMAL',stage=stage,batch=len(group))
            logits=model(**tensors);pool.step();log.append(path)
            return logits,path
        try:
            active=[r for r in requests if r.len_kv_cache<r.len_token_ids]
            while active:
                forward(active,32,'prefill');active=[r for r in active if r.len_kv_cache<r.len_token_ids]
            if len(log)!=block['expected_prefill_steps']:raise ValueError('Canonical prefill step count differs')
            for r,row in zip(requests,block['records']):r.token_ids.append(row['entry']['prompt_token_ids'][-1])
            for j in range(block['decode_steps']):
                logits,path=forward(requests,1,'scored_decode')
                if path['M']!=8 or path['bank']!=8 or path['executor']!='graph':raise ValueError('V1 scored decode must use native eight-query bank')
                probability=warp_probs(logits[:8],**warp);reference=ProbabilitySnapshot(probability).materialize()
                for i,(r,row) in enumerate(zip(requests,block['records'])):
                    tokens=row['output_ids']
                    if i<block['real'] and j<len(tokens):
                        trace=traces[i];lo,hi=trace['indptr'][j:j+2];source=(trace['indices'][lo:hi],trace['probabilities'][lo:hi])
                        metric=sparse_distance(source,reference[i]);ident=row['entry']['observation_id'];all_reference[i].append(reference[i])
                        metrics.append(dict(observation_id=ident,output_index=j,emitted_token=tokens[j],**metric,
                            source_path=payload['source_paths']['paths'][ident][j],reference_path=dict(path,query_row=i,request_queries=1),
                            source_support=dict(indices=source[0].tolist(),probabilities=source[1].tolist()),
                            reference_support=dict(indices=reference[i][0].tolist(),probabilities=reference[i][1].tolist())))
                    if j+1<block['decode_steps']:r.token_ids.append(tokens[j] if j<len(tokens) else 0)
            expected=sum(len(r['output_ids']) for r in block['records'][:block['real']])
            if len(metrics)!=expected:raise ValueError('Missing V1 scored rows')
            (directory/'rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in metrics))
            atomic_json(directory/'reference_path.json',dict(start_phase=block['start_phase'],forwards=log,
                padding_rows=8-block['real'],completed_row_rule='Feed recorded j after its prediction; thereafter token0, unscored'))
            artifacts=[directory/'rows.jsonl',directory/'reference_path.json']
            for i,(row,trace) in enumerate(zip(block['records'][:block['real']],all_reference)):
                if len(trace)!=len(row['output_ids']):raise ValueError('Incomplete canonical reference trace')
                path=directory/(row['entry']['observation_id']+'.npz');save_trace(path,trace);artifacts.append(path)
            failed=[r for r in metrics if not r['passed']]
            report=dict(key=block['key'],fingerprint=plan['fingerprint'],status='FAIL' if failed else 'PASS',observations=block['real'],
                checked_tokens=len(metrics),failed_tokens=len(failed),max_total_variation=max(r['total_variation'] for r in metrics),
                max_probability_error=max(r['max_probability_error'] for r in metrics),artifacts={p.name:digest(p) for p in artifacts})
            atomic_json(report_path,report);reports.append(report)
        finally:
            torch.cuda.synchronize()
            for r in requests:
                if r.kv_cache_ptr is not None:r.retire()
        atomic_json(out/'progress.json',dict(completed_blocks=len(reports),expected_blocks=len(payload['blocks'])))
    return reports,True
