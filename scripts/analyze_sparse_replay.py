"""Independently replay captured sparse categorical and rejection draws and locate the first changed state."""
import argparse
import json
from pathlib import Path
import numpy as np

def distribution(ids,values):
    return {int(i):float(v) for i,v in zip(ids,values) if v>0}

def sample(d,u):
    keys=np.asarray(sorted(d))
    cdf=np.cumsum([d[i] for i in keys],dtype=np.float64)
    return int(keys[np.searchsorted(cdf,min(u*cdf[-1],np.nextafter(cdf[-1],0.)),side='right')])

def probability(arr,prefix,slot,pos=None):
    idx=slot if pos is None else (slot,pos)
    return distribution(arr[prefix+'i'][idx],arr[prefix+'v'][idx])

def replay(root):
    draws=json.loads((root/'draws.json').read_text())
    counts=dict(proposal=0,acceptance_prefix=0,correction_or_bonus=0,bonus=0,uniform_checks=0)
    for j,meta in enumerate(draws):
        with np.load(root/f'round{j:03}.npz') as a:
            proposals=a['proposals'];b,k=proposals.shape
            tensors={key:a[key] for key in ('pi','pv','qi','qv','bi','bv','accept','correction','reject','bonus','outputs')}
        for slot,ident in enumerate(meta['requests']):
            u=meta['draws'][ident]
            if not (np.array_equal(u['accept'],tensors['accept'][slot]) and u['correction']==[tensors['correction'][slot]]):
                raise ValueError('RNG values changed between CPU draw and rejection inputs')
            counts['uniform_checks']+=1
            first=k;next_token=sample(probability(tensors,'b',slot),u['target'][-1])
            if next_token!=tensors['bonus'][slot]:raise ValueError('Bonus sampling divergence')
            counts['bonus']+=1
            for pos,x in enumerate(proposals[slot]):
                q=probability(tensors,'q',slot,pos);p=probability(tensors,'p',slot,pos)
                if sample(q,u['proposal'][pos])!=x:raise ValueError('Proposal CDF divergence')
                counts['proposal']+=1
                if first==k and u['accept'][pos]>=min(1.,p.get(x,0.)/q[x]):
                    first=pos
                    residual={i:float(np.float32(np.float32(v)-np.float32(q.get(i,0.)))) for i,v in p.items() if v>q.get(i,0.)}
                    if residual:
                        mass=np.float32(sum(residual.values()))
                        residual={i:float(np.float32(v/mass)) for i,v in residual.items()}
                    next_token=sample(residual or p,u['correction'][0])
            if first!=tensors['reject'][slot]:raise ValueError('First rejection diverges')
            counts['acceptance_prefix']+=1
            expected=[*proposals[slot,:first],next_token]+[-1]*(k-first)
            if not np.array_equal(expected,tensors['outputs'][slot]):raise ValueError('Correction/bonus output diverges')
            counts['correction_or_bonus']+=1
    return counts

def at_token(a,slot,pos):
    x=int(a['proposals'][slot,pos])
    q=probability(a,'q',slot,pos);p=probability(a,'p',slot,pos)
    return dict(token=x,p=p.get(x,0.),q=q[x],p_over_q=min(1.,p.get(x,0.)/q[x]),uniform=float(a['accept'][slot,pos]),
                first_reject=int(a['reject'][slot]),proposal_distribution=q,target_distribution=p)

def compare(left,right):
    first={};ma=json.loads((left/'draws.json').read_text());mb=json.loads((right/'draws.json').read_text())
    for j,(da,db) in enumerate(zip(ma,mb)):
        if 'rng' not in first and da!=db:first['rng']=j
        with np.load(left/f'round{j:03}.npz') as a,np.load(right/f'round{j:03}.npz') as b:
            for slot in range(len(da['requests'])):
                if 'selection_order' not in first or 'selection_membership' not in first:
                    x,y=a[f'selected{slot}'],b[f'selected{slot}']
                    if x.shape==y.shape:
                        ordered=(x!=y).any(-1)
                        membership=(np.sort(x,axis=-1)!=np.sort(y,axis=-1)).any(-1)
                        for key,mask in [('selection_order',ordered),('selection_membership',membership)]:
                            if mask.any() and key not in first:
                                layer,head=map(int,np.argwhere(mask)[0])
                                detail=dict(round=j,slot=slot,layer=layer,head=head,layer_heads=int(mask.sum()),
                                            same_membership=not bool(membership[layer,head]),selected=int(x.shape[-1]))
                                if j:
                                    with np.load(left/f'round{j-1:03}.npz') as prev_a,np.load(right/f'round{j-1:03}.npz') as prev_b:
                                        sa=prev_a[f'scores{slot}'][layer,head];sb=prev_b[f'scores{slot}'][layer,head]
                                    detail['previous_scores_equal']=np.array_equal(sa,sb)
                                    only_a=np.setdiff1d(x[layer,head],y[layer,head]);only_b=np.setdiff1d(y[layer,head],x[layer,head])
                                    detail['exchanged']=[[[int(i),float(s[i])] for i in idx[:8]] for idx,s in ((only_a,sa),(only_b,sb))]
                                first[key]=detail
                if 'context' not in first and not np.array_equal(a[f'prefix{slot}'],b[f'prefix{slot}']):first['context']=[j,slot]
            for label,keys in [('scores',[f'scores{i}' for i in range(len(da['requests']))]),('q',['qi','qv']),('p',['pi','pv']),
                              ('proposal',['proposals']),('reject',['reject']),('output',['outputs'])]:
                if label not in first and any(not np.array_equal(a[key],b[key]) for key in keys):
                    first[label]=j
            if 'decision' not in first:
                diff=a['reject']!=b['reject']
                if diff.any():
                    slot=int(np.flatnonzero(diff)[0]);pos=min(int(a['reject'][slot]),int(b['reject'][slot]))
                    first['decision']=dict(round=j,slot=slot,position=pos,inputs_identical_through_position=bool(np.array_equal(a['proposals'][slot,:pos+1],b['proposals'][slot,:pos+1])),
                        same_committed_prefix=bool(np.array_equal(a[f'prefix{slot}'],b[f'prefix{slot}'])),
                        ref=at_token(a,slot,pos),candidate=at_token(b,slot,pos))
    return dict(rounds=len(ma),first=first)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('left',type=Path);p.add_argument('right',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=dict(left=str(a.left),right=str(a.right),replay=[replay(root) for root in (a.left,a.right)],comparison=compare(a.left,a.right))
    a.out.write_text(json.dumps(result,indent=2,default=lambda x:x.item())+'\n')
