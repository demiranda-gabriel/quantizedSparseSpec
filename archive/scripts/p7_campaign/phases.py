"""Per-phase wall summary of a run's iterations.jsonl (CPU). Usage: phases.py RUN_DIR..."""
import json,sys
from collections import defaultdict
from pathlib import Path
def phases(run):
    run=Path(run);it=next(run.glob('b*_*/iterations.jsonl'));res=json.loads((it.parent/'result.json').read_text())
    ph=defaultdict(lambda:[0,0.])
    for line in it.open():
        r=json.loads(line);ph[r['phase']][0]+=1;ph[r['phase']][1]+=r['wall_seconds']
    return res,{k:dict(n=v[0],wall=v[1],ms=1000*v[1]/v[0]) for k,v in ph.items()}
if __name__=='__main__':
    for run in sys.argv[1:]:
        res,ph=phases(run)
        print(Path(run).name,'sec %.1f tok %d tps %.1f E_R %s'%(res['seconds'],res['output_tokens'],res['output_tokens_per_second'],res.get('E_R')))
        print('   '+'  '.join('%s n=%d %.2fms %.1f%%'%(k,v['n'],v['ms'],100*v['wall']/res['seconds']) for k,v in ph.items()))
