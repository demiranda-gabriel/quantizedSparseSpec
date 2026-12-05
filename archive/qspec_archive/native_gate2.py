"""Frozen V1 coverage, source-path reconstruction and sparse probability metrics."""
from __future__ import annotations
import collections,json
from pathlib import Path
import numpy as np
from qspec_archive.native_preservation import POLICY,fingerprint,blocks

POLICY_FP='ea0b65435514f6d14ecd03d84533762d3c76af38ef3f4e96094895420b8716f8'


def check_policy(decision):
    if decision['policy']!=POLICY or decision['policy_fingerprint']!=POLICY_FP or fingerprint(POLICY)!=POLICY_FP:
        raise ValueError('Frozen same-engine preservation policy differs')


def executor(M,banks):
    eligible=[b for b in banks if b>=M and (b-M)/M<1]
    return dict(M=M,bank=min(eligible) if eligible else None,executor='graph' if eligible else 'eager')


def source_paths(records,iterations,rounds,entries,unit,cfg):
    """Replay saved lifecycle; map every committed output to its producing target call."""
    byid={r['entry']['observation_id']:r for r in records};B=unit['batch'];k=unit['k']
    order=[r['observation_id'] for r in entries]+sorted((i for i in byid if i.startswith('filler-')),key=lambda i:int(i[7:]))
    scored={r['observation_id'] for r in entries};main={};boot=[];states={};done=set();admitted=cursor=0;primed=False;last_verify=None
    paths={i:[None]*len(r['output_ids']) for i,r in byid.items()};prefills=collections.defaultdict(list)
    def terminal(s):return byid[s['id']]['finish_reason']!='none' and s['n']==len(byid[s['id']]['output_ids'])
    def advance(s,n):
        s['n']+=n
        if s['n']>len(byid[s['id']]['output_ids']):raise ValueError('Source commit exceeds saved outputs')
    def retire(s):
        if not terminal(s):raise ValueError('Invalid source retirement')
        done.add(s['id']);main.pop(s['slot'],None)
    def fill():
        nonlocal admitted,boot,primed
        if scored<=done:return
        for slot in sorted(set(range(B))-set(main)):
            ident=order[admitted];admitted+=1;r=byid[ident]
            if r['entry']['slot']!=slot:raise ValueError('Source refill slot differs')
            s=dict(id=ident,slot=slot,P=len(r['entry']['prompt_token_ids']),kv=0,n=0);states[ident]=s;boot.append(s)
        primed=False
    def put(s,j,path):
        if 0<=j<len(paths[s['id']]):
            if paths[s['id']][j] is not None:raise ValueError('Output has multiple source producing paths')
            paths[s['id']][j]=dict(path,conditioning_length=s['P']+j)
    fill()
    for index,row in enumerate(iterations):
        phase=row['phase'];group=boot if phase=='prefill' else [main[i] for i in sorted(main)]
        if len(group)!=row['batch'] or [s['kv'] for s in group]!=row['contexts']:raise ValueError('Source path lifecycle/context differs')
        queries=[min(cfg['prefill_query_cap']//B,s['P']-s['kv']) if phase=='prefill' else k+1 if phase=='verify' else 0 if phase=='stall' else 1 for s in group]
        total=sum(queries);bank=executor(total,sorted({B,B*(k+1),256})) if total else dict(M=0,bank=None,executor='none')
        ptr=np.concatenate(([0],np.cumsum(queries))).tolist()
        scene=dict(iteration=index,role=phase,phase=index%2,batch=len(group),**bank)
        if phase=='prefill':
            remaining=[]
            for i,s in enumerate(group):
                p=dict(scene,request_queries=queries[i],query_row=ptr[i+1]-1,request_query_row=queries[i]-1)
                prefills[s['id']].append(dict(scene,query_start=s['kv'],request_queries=queries[i]))
                s['kv']+=queries[i]
                if s['kv']==s['P']:
                    put(s,0,p);advance(s,1)
                    if terminal(s):retire(s)
                    else:main[s['slot']]=s
                else:remaining.append(s)
            boot=remaining
            if not boot and len(main)<B and not scored<=done:fill()
        elif phase=='normal':
            if unit['mode']!='full' or len(main)!=B:raise ValueError('Invalid full source path')
            for i,s in enumerate(group):
                put(s,s['kv']-s['P']+1,dict(scene,request_queries=1,query_row=i,request_query_row=0));s['kv']+=1
            newly=[]
            if primed:
                for s in group:
                    advance(s,1)
                    if terminal(s):newly.append(s)
            for s in newly:retire(s)
            if newly:
                for s in list(main.values()):
                    advance(s,1)
                    if terminal(s):retire(s)
                primed=False
                if not scored<=done:fill()
            else:primed=True
        elif phase in ('draft','verify'):
            if unit['mode']!='pillar':raise ValueError('Invalid sparse source path')
            if phase=='verify':last_verify=(scene,dict((s['id'],i) for i,s in enumerate(group)))
            for s in group:s['kv']+=1
        elif phase=='stall':
            events=rounds[cursor:cursor+B];cursor+=B;newly=[]
            if last_verify is None or len(events)!=B:raise ValueError('Missing source verify event')
            for s,e in zip(group,events):
                if e['observation_id']!=s['id'] or e['before_output']!=s['n'] or e['kv_before']!=s['kv']:raise ValueError('Source verifier cursor differs')
                base,i=last_verify
                for j in range(e['before_output'],e['after_output']):
                    q=j-e['before_output'];put(s,j,dict(base,request_queries=k+1,query_row=i[s['id']]*(k+1)+q,request_query_row=q))
                advance(s,e['appended']);s['kv']=e['kv_after']
                if terminal(s):newly.append(s)
            for s in newly:retire(s)
            if newly and not scored<=done:fill()
        else:raise ValueError('Unknown source phase')
    if not scored<=done or admitted!=len(records) or cursor!=len(rounds):raise ValueError('Incomplete source lifecycle')
    if any(s['n']!=len(byid[i]['output_ids']) for i,s in states.items()) or any(p is None for ps in paths.values() for p in ps):
        raise ValueError('Missing emitted-row source path')
    return dict(paths=paths,prefills=dict(prefills))


def sparse_distance(a,b):
    ai,av=a;bi,bv=b
    ids=np.union1d(ai,bi);x=np.zeros(len(ids),np.float64);y=x.copy()
    x[np.searchsorted(ids,ai)]=av;y[np.searchsorted(ids,bi)]=bv;delta=np.abs(x-y)
    tv=float(delta.sum()*.5);maximum=float(delta.max())
    return dict(total_variation=tv,max_probability_error=maximum,
        passed=tv<=POLICY['total_variation'] and maximum<=POLICY['max_probability_error'])


def block_specs(records):
    phase=0;out=[]
    for index,(group,real) in enumerate(blocks(records)):
        prefill=max((len(r['entry']['prompt_token_ids'])-2)//32+1 if len(r['entry']['prompt_token_ids'])>1 else 0 for r in group)
        count=max(len(r['output_ids']) for r in group)
        out.append(dict(key=f'block{index:04d}',records=group,real=real,start_phase=phase,expected_prefill_steps=prefill,decode_steps=count))
        phase=(phase+prefill+count)%2
    return out
