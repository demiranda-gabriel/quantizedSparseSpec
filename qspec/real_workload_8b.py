"""Retokenize the validated real cohort for pinned Qwen3-8B; no weights loaded."""
from __future__ import annotations
import json
from pathlib import Path
from .real_workload import build_workload,fp,file_sha,SAMPLING

MODEL='Qwen/Qwen3-8B'


def capacity_requirement(shape,batch,k,max_prompt,cap):
    if any(type(v) is not int or v<=0 for v in (batch,k,max_prompt,cap)):raise ValueError('Invalid capacity geometry')
    token_bytes=shape['num_hidden_layers']*shape['num_key_value_heads']*shape['head_dim']*2*2
    pages=batch*(max_prompt+cap+k+2)+batch
    return dict(worst_case_pages=pages,bytes_per_token=token_bytes,worst_case_kv_bytes=pages*token_bytes,
        scope='Conservative full occupied batch including provisional suffix and guard headroom; no batch/cap shrink')


def retokenize(source,*,revision,eos_ids,problems,format_tokens,tokenizer_files):
    if source['model']!='Qwen/Qwen3-1.7B' or source['sampling']!=SAMPLING:raise ValueError('Require validated original real cohort')
    if fp({k:v for k,v in source.items() if k!='fingerprint'})!=source['fingerprint']:raise ValueError('Corrupt source workload')
    if not revision or not eos_ids or any(type(t) is not int or t<0 for t in eos_ids):raise ValueError('Invalid target pin/EOS')
    entries=[];cached={};matched=0
    for entry in source['entries']:
        problem=problems[entry['problem_id']]
        if problem.gold_answer!=entry['gold_answer'] or problem.meta['revision']!=entry['dataset_revision']:
            raise ValueError('Retokenization gold/dataset identity differs')
        if entry['problem_id'] not in cached:cached[entry['problem_id']]=list(format_tokens(problem))
        ids=cached[entry['problem_id']]
        if not ids or any(type(t) is not int or t<0 for t in ids):raise ValueError('Invalid 8B prompt IDs')
        entries.append(dict(entry,prompt_token_ids=ids));matched+=ids==entry['prompt_token_ids']
    result=dict(source,model=MODEL,model_revision=revision,eos_ids=sorted(set(eos_ids)),entries=entries,
        source_model=source['model'],source_workload_fingerprint=source['fingerprint'],
        source_files=dict(source['source_files'],**tokenizer_files),
        prompt_policy='Pinned 8B tokenizer/chat template applied to the same validated questions and gold; seeds/cohort unchanged',
        retokenization=dict(observations=len(entries),unique_problems=len(cached),identical_1p7b_prompt_ids=matched,
            cap_policy='Sampling manifest remains16k; an explicit diagnostic cap in each run plan is shared across all three arms'))
    result.pop('fingerprint',None);result['fingerprint']=fp(result);return result


def build(project, *, samples_per_problem=2):
    from .data import load_benchmark,format_prompt,read_manifest
    from transformers import AutoTokenizer
    project=Path(project);manifest=read_manifest(project/'hf_cache')
    original=project/'hf_cache/hub/models--Qwen--Qwen3-1.7B/snapshots'/manifest['models']['Qwen/Qwen3-1.7B']['revision']
    # A local path also prevents Transformers' tokenizer-regex model-info probe
    # from attempting network access despite local_files_only on a repo ID.
    source=build_workload(project,samples_per_problem=samples_per_problem,tokenizer=AutoTokenizer.from_pretrained(str(original),local_files_only=True))
    revision=manifest['models'][MODEL]['revision']
    cache=project/'hf_cache/hub/models--Qwen--Qwen3-8B'
    if (cache/'refs/main').read_text().strip()!=revision:raise ValueError('8B cached revision differs')
    snapshot=cache/'snapshots'/revision
    files={str(snapshot/name):file_sha(snapshot/name) for name in ('config.json','generation_config.json','tokenizer_config.json','tokenizer.json')}
    generation=json.loads((snapshot/'generation_config.json').read_text());eos=generation['eos_token_id']
    eos=[eos] if isinstance(eos,int) else eos
    tokenizer=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True)
    problems={p.problem_id:p for ds in sorted({e['dataset'] for e in source['entries']})
        for p in load_benchmark(ds,cache_dir=project/'hf_cache',offline=True)}
    return retokenize(source,revision=revision,eos_ids=eos,problems=problems,
        format_tokens=lambda p:format_prompt(p,tokenizer,tokenize=True),tokenizer_files=files)
