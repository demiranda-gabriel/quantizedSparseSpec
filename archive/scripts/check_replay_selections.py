"""Validate the native top-k set in every observed layer/head and quantify cutoff ties."""
import argparse
import json
from pathlib import Path
import numpy as np

def check(path):
    checked=ties=wrong=duplicates=0
    previous=None
    for p in sorted(path.glob('round*.npz')):
        with np.load(p) as data:
            b,k=data['proposals'].shape
            if previous is not None:
                for i in range(b):
                    selected=data[f'selected{i}']
                    if not selected.shape[-1]: continue
                    scores=previous[i][...,:-(k+2)]
                    if selected.max()>=scores.shape[-1] or selected.min()<0:raise ValueError('Foreign logical page')
                    n=selected.shape[-1]
                    top=np.partition(scores,-n,axis=-1)[...,-n:]
                    chosen=np.take_along_axis(scores,selected,axis=-1)
                    wrong+=int((np.sort(top,-1)!=np.sort(chosen,-1)).any(-1).sum())
                    duplicates+=int((np.diff(np.sort(selected,-1),axis=-1)==0).any(-1).sum())
                    threshold=top.min(-1,keepdims=True)
                    ties+=int(((scores==threshold).sum(-1)>(top==threshold).sum(-1)).sum())
                    checked+=top.shape[0]*top.shape[1]
            previous=[data[f'scores{i}'] for i in range(b)]
    return dict(layer_head_selections=checked,cutoff_ties=ties,wrong_topk_value_multisets=wrong,duplicate_indices=duplicates)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    (a.root/'topk_validation.json').write_text(json.dumps(check(a.root),indent=2)+'\n')
