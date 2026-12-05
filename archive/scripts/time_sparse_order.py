"""Measure the standalone per-batch cost of postprocessing native sparse selections on one A100."""
import argparse
import json
import statistics
import time
from pathlib import Path
import numpy as np
import torch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.sparsespec_build import assert_compute_node

def measure(path,context):
    with np.load(path/'round020.npz') as a,np.load(path/'round019.npz') as previous:
        B,k=a['proposals'].shape
        states=[]
        for i in range(B):
            original=previous[f'scores{i}'][...,:-(k+2)]
            size=original.shape[-1] if context is None else context
            n=a[f'selected{i}'].shape[-1] if context is None else max(128,int(np.ceil(.2*size)))-5
            scores=np.tile(original,(1,1,(size+original.shape[-1]-1)//original.shape[-1]))[...,:size].copy()
            # Non-monotone physical page mapping models the general case; compare order by logical KV position.
            pages=np.random.default_rng(100+i).permutation(size).astype(np.int32)
            idx=(a[f'selected{i}'] if context is None else np.argpartition(scores,-n,axis=-1)[...,-n:])
            device=torch.device('cuda',0)
            states.append((pages,torch.as_tensor(pages,device=device),torch.as_tensor(pages[idx],device=device),
                           torch.as_tensor(scores,device=device),n))
    def run(method):
        for pages,gpages,gselected,gscores,n in states:
            if method=='noop':continue
            if method in ('cpu_order','cpu_stable'):
                raw=gselected.cpu().numpy();ranks=np.argsort(pages);loc=ranks[np.searchsorted(pages[ranks],raw)]
                if method=='cpu_stable':
                    cpu_scores=gscores.cpu().numpy()
                    loc=np.argsort(-cpu_scores.astype(np.float32),axis=-1,kind='stable')[...,:n].copy()
                loc.sort(axis=-1)
                scratch=torch.from_numpy(pages[loc]).to(gselected.device)
            else:
                if method=='gpu_order':
                    inv=torch.empty_like(gpages);inv.scatter_(0,gpages.long(),torch.arange(len(pages),device=gpages.device,dtype=gpages.dtype))
                    loc=inv[gselected.long()]
                else:
                    loc=gscores.argsort(dim=-1,descending=True,stable=True)[...,:n]
                scratch=gpages[loc.sort(-1).values.long()]
            # Match the post-selection destination write; keep the source fixed across repeats.
            destinations[len(pages),gselected.data_ptr()].copy_(scratch)
    destinations={(len(pages),selected.data_ptr()):torch.empty_like(selected) for pages,_,selected,_,_ in states}
    methods=['noop','cpu_order','cpu_stable','gpu_order','gpu_stable'];durations={m:[] for m in methods}
    for nrepeat in range(15):
        for m in (methods if nrepeat%2==0 else reversed(methods)):
            torch.cuda.synchronize();start=time.perf_counter();run(m);torch.cuda.synchronize()
            if nrepeat>=3:durations[m].append((time.perf_counter()-start)*1000)
    baseline=statistics.median(durations['noop'])
    return dict(context=context or 'actual round 20',lengths=[len(s[0]) for s in states],kept=[s[-1] for s in states],
                incremental_batch_ms={m:statistics.median(times)-baseline for m,times in durations.items()},samples=durations)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--probe',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();assert_compute_node()
    if torch.cuda.get_device_capability()!=(8,0):raise ValueError('Requires A100')
    result=dict(device=torch.cuda.get_device_name(),scope='One warmed post-selection pass per batch VERIFY. GPU/host sync at boundaries; native top-k, drafting and model verification excluded. Long shapes tile captured FP16 scores; they are sensitivity measurements.',
                results=[measure(args.probe,c) for c in (None,2048,8192)])
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
