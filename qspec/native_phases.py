"""CPU-safe accounting for a serialized native-engine phase profile.

Each iteration wall span is disjoint. Native score GPU spans are nested inside
model forward; selection/rejection spans inside update. Never add nested spans
to their inclusive parent when constructing c/v/o.
"""
from __future__ import annotations
from collections import defaultdict
import time
import numpy as np


def admit_oracle_batch(scheduler, pending, admit_one):
    """Component profiler only: fill available oracle slots before one forward.

    Native admission intentionally breaks after one request. Equal-length inputs
    consequently finish prefill on different iterations and never synchronize.
    Repeat its unchanged capacity checks until full or no progress is possible.
    """
    if scheduler.admit_policy != 'oracle':
        raise ValueError('Synchronized component profile requires oracle admission')
    while pending and len(scheduler.active_requests) < scheduler.max_batch_size:
        before = len(pending)
        admit_one(scheduler, pending)
        if len(pending) >= before:
            break


class PhaseRecorder:
    def __init__(self,cuda,clock=time.perf_counter):
        self.cuda=cuda;self.clock=clock;self.enabled=False;self.current=None;self.rows=[]

    def start(self,info):
        self.finish()
        self.cuda.synchronize()
        self.current=dict(**info,components_wall_ms={},device_ms={},_events=[],_start=self.clock())

    def wall(self,name,fn):
        if not self.enabled or self.current is None:return fn()
        self.cuda.synchronize();start=self.clock()
        result=fn();self.cuda.synchronize()
        d=self.current['components_wall_ms'];d[name]=d.get(name,0.)+(self.clock()-start)*1000
        return result

    def device(self,name,fn):
        if not self.enabled or self.current is None:return fn()
        start=self.cuda.Event(enable_timing=True);end=self.cuda.Event(enable_timing=True)
        start.record();result=fn();end.record()
        self.current['_events'].append((name,start,end))
        return result

    def finish(self):
        if self.current is None:return
        self.cuda.synchronize();row=self.current;self.current=None
        row['wall_ms']=(self.clock()-row.pop('_start'))*1000
        for name,start,end in row.pop('_events'):
            row['device_ms'][name]=row['device_ms'].get(name,0.)+start.elapsed_time(end)
        self.rows.append(row)


def stats(values):
    a=np.array(values,dtype=float)
    if not len(a):return dict(n=0,mean=None,median=None,p10=None,p90=None)
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),
                p10=float(np.quantile(a,.1)),p90=float(np.quantile(a,.9)))


def band(rows,width):
    low=min(r['context_min'] for r in rows);high=max(r['context_max'] for r in rows)
    start=(low//width)*width
    return (start,start+width) if high<start+width else None


def cycles(rows,batch,k,width=256):
    """Only pure, full-batch, full-k, nonterminal, post-cold-start cycles."""
    pending=[];result=[];excluded=defaultdict(int)
    for row in rows:
        if row['phase']=='draft':pending.append(row);continue
        if row['phase']!='verify':
            if pending:excluded['interrupted_phase']+=1
            pending=[];continue
        group=pending+[row];pending=[];reasons=[]
        if len(group)!=k+1 or any(r['phase']!='draft' for r in group[:-1]):reasons.append('not_full_k_cycle')
        if any(r['batch']!=batch for r in group):reasons.append('partial_batch')
        rounds=row.get('rounds',[])
        if len(rounds)!=batch or any(r['n_proposed']!=k for r in rounds):reasons.append('proposal_count')
        if any(r.get('cold',True) for r in rounds):reasons.append('cold_start')
        if any(r['terminal_reason']!='none' for r in rounds) or any(r.get('completed',0) for r in group):reasons.append('terminal')
        context_band=band(group,width)
        if context_band is None:reasons.append('crosses_context_band')
        if reasons:
            for reason in set(reasons):excluded[reason]+=1
            continue
        total=sum(r['wall_ms'] for r in group)
        draft=sum(r['wall_ms'] for r in group[:-1])
        verify=row['components_wall_ms'].get('model',0.)
        overhead=total-draft-verify
        if overhead<-.001:raise ValueError('Nested/parent timing accounting inconsistent')
        result.append(dict(band=list(context_band),batch=batch,k=k,cycle_ms=total,
            draft_step_ms=draft/k,verify_forward_including_score_ms=verify,
            other_verify_ms=max(0.,overhead),E_R=sum(r['n_appended'] for r in rounds)/batch,
            context_min=min(r['context_min'] for r in group),context_max=max(r['context_max'] for r in group),
            score_device_ms=sum(r['device_ms'].get('score',0.) for r in group),
            select_device_ms=sum(r['device_ms'].get('select',0.) for r in group),
            rejection_device_ms=sum(r['device_ms'].get('rejection',0.) for r in group)))
    return result,dict(excluded)


def summarize(results,*,width=256,min_samples=20):
    target=defaultdict(list);spec=defaultdict(list);excluded={}
    for result in results:
        unit=result['unit'];b=unit['batch'];k=result['config']['k'];rows=result['iterations']
        if unit['mode']=='full':
            for r in rows:
                bucket=band([r],width)
                if r['phase']=='target' and r['batch']==b and not r.get('completed',0) and bucket:
                    target[(b,*bucket)].append(r['wall_ms'])
        else:
            valid,why=cycles(rows,b,k,width);excluded[unit['name']]=why
            for c in valid:spec[(b,*c['band'])].append(c)
    groups=[]
    for key in sorted(set(target)|set(spec)):
        b,lo,hi=key;t=target[key];cs=spec[key];metrics={}
        for name in ('cycle_ms','draft_step_ms','verify_forward_including_score_ms','other_verify_ms',
                     'score_device_ms','select_device_ms','rejection_device_ms','E_R'):
            metrics[name]=stats([x[name] for x in cs])
        complete=len(t)>=min_samples and len(cs)>=min_samples
        ledger=None
        if complete:
            T=float(np.mean(t));D=metrics['draft_step_ms']['mean'];V=metrics['verify_forward_including_score_ms']['mean']
            O=metrics['other_verify_ms']['mean'];R=metrics['E_R']['mean'];k=next(r['config']['k'] for r in results if r['unit']['mode']=='pillar')
            if T<=0:raise ValueError('Nonpositive target timing')
            ledger=dict(c=D/T,v_including_score=V/T,o_other=O/T,
                E_R=R,k=k,native_serialized_S=R/(k*D/T+V/T+O/T),
                identity_residual_ms=metrics['cycle_ms']['mean']-(k*D+V+O))
        groups.append(dict(batch=b,context_band=[lo,hi],status='measured_serialized_native' if complete else 'insufficient_valid_samples',
            target_step_ms=stats(t),sparse_metrics=metrics,ledger=ledger,
            observed_sparse_context=[min(c['context_min'] for c in cs),max(c['context_max'] for c in cs)] if cs else None))
    return dict(label='Instrumented serialized native sparse costs; NOT combined-W4 costs or a GO test',
        score_accounting='Score is nested in v; selection/rejection and remaining verify iteration cost are in o. Never add nested device spans again.',
        context_band_width=width,min_valid_samples=min_samples,groups=groups,excluded_cycles=excluded)
