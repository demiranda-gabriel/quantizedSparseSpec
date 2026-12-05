"""Focal-observation sampling, explicit phase coverage, and bounded lossless storage."""
from __future__ import annotations
import json,zipfile,hashlib,threading
from pathlib import Path
import numpy as np
from qspec_archive.path_state import Budget,KVJournal
from qspec.generation import atomic_json
from qspec.real_workload import RefillPool

FRACTIONS=(0.,.1,.3,.5,.7,.9)


def assign_phase(pool,selection):
    import torch
    torch.cuda.synchronize()
    selection['natural_phase_before_assignment']=pool.phase
    selection['synchronized_before_phase_assignment']=True
    pool.phase_idx=selection['assigned_phase']


class CoveragePool(RefillPool):
    def __init__(self,entries,diagnostic):
        super().__init__(entries,8);self.diagnostic=diagnostic;self.completed=set(diagnostic.coverage.retired)
    @property
    def done(self):return self.diagnostic.complete
    def fill(self,slot):
        while self.next_scored<len(self.entries) and self.entries[self.next_scored]['observation_id'] in self.completed:self.next_scored+=1
        return super().fill(slot)


def coverage_spec(records):
    scored=[r for r in records if r['entry']['scored']]
    if len(scored)!=60 or len({r['entry']['observation_id'] for r in scored})!=60:raise ValueError('Require exactly60 unique scored observations')
    targets={r['entry']['observation_id']:[max(1,int(f*len(r['output_ids']))) for f in FRACTIONS] for r in scored}
    special=sorted(targets,key=lambda i:hashlib.sha256(('v2-controls:'+i).encode()).hexdigest())[:20]
    return dict(targets=targets,fractions=list(FRACTIONS),special_observations=special,filler_steps=40,target_steps=400,
        interpretation='One designated focal observation per VERIFY step; companions incidental; <=6 focal cases per scored observation. Source-length milestones are prospective, not exact live quantiles; early-terminal unreached milestones reported explicitly. Both phases deliberately assigned after synchronization before the actual VERIFY forward.')


class Coverage:
    def __init__(self,spec,cases=(),retired=None):
        self.spec=spec;self.cases=list(cases);self.retired=dict(retired or {})
    def counts(self):
        result={i:0 for i in self.spec['targets']};fill=0;phases=[0,0];special=0
        for c in self.cases:
            s=c['coverage'];phases[s['assigned_phase']]+=1;special+=int(s['controls'])
            if s['kind']=='scored':result[s['observation_id']]+=1
            else:fill+=1
        return result,fill,phases,special
    @property
    def complete(self):
        counts,fill,phases,special=self.counts()
        return set(self.retired)==set(counts) and min(counts.values())>=1 and max(counts.values())<=6 and fill>=self.spec['filler_steps'] and special==20 and abs(phases[0]-phases[1])<=1
    def choose(self,group):
        counts,fill,phases,special=self.counts();choices=[]
        special_done={c['coverage']['observation_id'] for c in self.cases if c['coverage']['controls']}
        for i,r in enumerate(group):
            ident=r.real_entry['observation_id'];n=len(r.real_committed)
            if r.real_entry['scored']:
                slot=counts[ident]
                if slot>=6 or n<self.spec['targets'][ident][slot]:continue
                choices.append(((0 if slot==0 else 1,slot,self.spec['targets'][ident][slot],ident),i,r,slot,'scored'))
            elif fill<self.spec['filler_steps'] or (set(self.retired)==set(counts) and abs(phases[0]-phases[1])>1):
                choices.append(((2,0,n,ident),i,r,fill,'filler'))
        if not choices:return None
        _,i,r,slot,kind=min(choices,key=lambda x:x[0]);ident=r.real_entry['observation_id']
        controls=kind=='scored' and ident in self.spec['special_observations'] and ident not in special_done
        phase=special%2 if controls else int(phases[1]<phases[0])
        return dict(observation_id=ident,request=i,slot=slot,kind=kind,assigned_phase=phase,controls=controls,
            committed_outputs=len(r.real_committed),source_context_target=self.spec['targets'][ident][slot] if kind=='scored' else None,
            phase_assignment='Explicit synchronized diagnostic intervention; not natural timing path')
    def report(self):
        counts,fill,phases,special=self.counts()
        return dict(scored_focal_counts=counts,scored_observations_covered=sum(v>0 for v in counts.values()),retired_scored=len(self.retired),
            filler_steps=fill,phase_counts=phases,control_steps=special,target_steps=400,actual_steps=len(self.cases),
            unreached_milestones={i:self.spec['targets'][i][n:] for i,n in counts.items() if n<6},
            completion_rule='All60 scored observations contribute and retire; <=6 focal samples each; >=40 filler cases;20 control cases; phase imbalance<=1. Approximate400 target, live EOS may leave declared source-derived milestones unreached.')


class CompactBudget(Budget):
    def __init__(self,*a,**kw):self.lock=threading.RLock();super().__init__(*a,**kw)
    def reserve(self,n):
        with self.lock:return super().reserve(n)
    def npz(self,path,**arrays):
        upper=sum(a.nbytes for a in arrays.values())+65536;self.reserve(upper)
        with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as archive:
            for name,a in arrays.items():
                with archive.open(name+'.npy','w',force_zip64=True) as f:np.lib.format.write_array(f,a,allow_pickle=False)
        with self.lock:self.used-=upper-Path(path).stat().st_size


class ActiveJournal:
    """Independent per-request scratch; at most3 concurrent CPU writers."""
    def __init__(self,root,budget,capacity):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.budget=budget;self.capacity=capacity;self.items={};self.lock=threading.Lock()
    def put(self,key,*a,**kw):
        with self.lock:
            if key not in self.items:self.items[key]=KVJournal(self.root,self.budget,self.capacity)
            journal=self.items[key]
        return journal.put(key,*a,**kw)
    def forget(self,key):
        with self.lock:journal=self.items.pop(key,None)
        if journal is not None:
            with self.budget.lock:journal.close()
    def close(self):
        for key in list(self.items):self.forget(key)


def keep_state(policy,casekey,rows):
    if policy=='all':return True
    if policy!='inequality-plus-10pct':raise ValueError('Unknown journal policy')
    # Full raw/CSR rows are always saved, even when equal-state journaling is sampled.
    unequal=any(not r['bitwise_equal'] or (r['comparison']!='normal_single' and not r['raw_bitwise_equal']) for r in rows)
    return unequal or int(hashlib.sha256(('journal-seed20261124:'+casekey).encode()).hexdigest(),16)%10==0
