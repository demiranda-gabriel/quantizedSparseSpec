"""Freeze level 1–2 MATH candidates and later select EOS finishers with fresh seeds."""
import argparse
import json
import random
import sys
from pathlib import Path
from launch import ROOT, PROJECT
sys.path.insert(0,str(PROJECT/'code_astra_p6'))
from qspec.real_workload import fp
from qspec.data import load_benchmark, format_prompt
from transformers import AutoTokenizer

def freeze(name, entries, description):
    reference=json.loads((PROJECT/'results/P2/real_workload_8b/workload.json').read_text())
    result={key:reference[key] for key in ('schema_version','model','model_revision','eos_ids','sampling','accuracy_policy','throughput_policy','refill_policy')}
    result.update(entries=entries,unique_problems=len({e['problem_id'] for e in entries}),prompt_policy=description)
    result['fingerprint']=fp(result)
    dest=ROOT/(name+'.json')
    if dest.exists() and json.loads(dest.read_text())!=result:raise ValueError('Changed frozen workload '+name)
    dest.write_text(json.dumps(result,indent=2)+'\n')
    print(name,len(entries),max(len(e['prompt_token_ids']) for e in entries),result['fingerprint'])

def sample(e,tag,rep):
    seed=int(fp([tag,e['problem_id'],rep])[:8],16)
    return dict(e,source_seed=seed,source_sample_idx=rep,sample_idx=rep,seed=seed,observation_id=fp([tag,e['problem_id'],rep])[:20])

def main():
    p=argparse.ArgumentParser();p.add_argument('--select',action='store_true');a=p.parse_args()
    if a.select:
        path=ROOT/'e1_pilot_b16_c2048_r1_base/b16_bf16_full/records.jsonl'
        candidates=[r['entry'] for r in map(json.loads,path.read_text().splitlines()) if r['entry']['scored'] and r['finish_reason']=='eos']
        if len(candidates)<30:raise ValueError('Need more EOS candidates')
        rng=random.Random(20261128); chosen=rng.sample(sorted(candidates,key=lambda e:e['problem_id']),30)
        entries=[sample({k:v for k,v in e.items() if k not in ('scored','slot')},'p6-short-eval',rep) for rep in (0,1) for e in chosen]
        freeze('short_workload',entries,'30 pilot EOS finishers from MATH-500 levels 1–2, two fresh evaluation seeds per problem.')
        return
    base=json.loads((PROJECT/'results/P2/real_workload_8b/workload.json').read_text())
    seen={e['problem_id'] for e in base['entries']}
    snapshot=PROJECT/'hf_cache/hub/models--Qwen--Qwen3-8B/snapshots'/base['model_revision']
    tok=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True)
    candidates=[]
    for p in load_benchmark('math500',cache_dir=PROJECT/'hf_cache'):
        if p.problem_id in seen or p.meta['level']>2:continue
        ids=list(format_prompt(p,tok,tokenize=True))
        if len(ids)>200:continue
        candidates.append(dict(problem_id=p.problem_id,dataset='math500',dataset_revision=p.meta['revision'],level=p.meta['level'],prompt_token_ids=ids,gold_answer=p.gold_answer))
    rng=random.Random(20261128);picked=rng.sample(candidates,min(len(candidates),80))
    freeze('pilot', [sample(e,'p6-short-pilot',0) for e in picked], 'Uniform seeded sample of up to 80 unseen level 1–2 MATH-500 questions with prompts at most 200 tokens to fit B32. Pilot cap 2048.')
if __name__=='__main__': main()
