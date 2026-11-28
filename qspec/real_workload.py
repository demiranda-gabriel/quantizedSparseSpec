"""P2.9 immutable pilot inputs, repeated observations and terminal/refill accounting."""
from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass,field
from pathlib import Path

SAMPLING=dict(temperature=.6,top_p=.95,top_k=20,max_new_tokens=16384,repetition_penalty=1.)
MODEL='Qwen/Qwen3-1.7B'


def fp(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def observation_seed(source_seed,repeat):
    if type(source_seed) is not int or source_seed<0 or type(repeat) is not int or repeat<0:raise ValueError('Invalid observation seed/repeat')
    return source_seed if repeat==0 else int(hashlib.sha256(f'{source_seed}:P2.9:{repeat}'.encode()).hexdigest()[:15],16)


def _rows(path):
    text=path.read_text()
    if not text.endswith('\n'):raise ValueError(f'Incomplete committed JSONL:{path}')
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def build_workload(project,*,source=None,samples_per_problem=2,problems=None,tokenizer=None):
    """Read committed prompt IDs verbatim; re-tokenize pinned questions to validate gold linkage.

    Inject problems/tokenizer only in CPU fixtures. No model weights are loaded.
    """
    from .data import load_benchmark,load_tokenizer,format_prompt,read_manifest
    project=Path(project).resolve();source=Path(source or project/'results/A/pilot_vllm_bf16').resolve()
    if type(samples_per_problem) is not int or not 1<=samples_per_problem<=32:raise ValueError('samples-per-problem1..32')
    if not (source/'DONE').is_file():raise ValueError('Pilot source has not committed DONE')
    records=_rows(source/'records.jsonl');tokens=_rows(source/'tokens.jsonl')
    if not records or not tokens:raise ValueError('Empty pilot workload')
    key=lambda r:(r['dataset'],r['problem_id'],r['sample_idx'])
    indexed={key(r):r for r in records}
    if len(indexed)!=len(records) or len({key(r) for r in tokens})!=len(tokens) or set(indexed)!={key(r) for r in tokens}:
        raise ValueError('Pilot record/token identities differ or duplicate')
    manifest=read_manifest(project/'hf_cache');revision=manifest['models'][MODEL]['revision']
    if problems is None:
        problems={p.problem_id:p for dataset in sorted({r['dataset'] for r in tokens}) for p in load_benchmark(dataset,cache_dir=project/'hf_cache',offline=True)}
    if tokenizer is None:tokenizer=load_tokenizer(MODEL,cache_dir=project/'hf_cache',offline=True)
    cache=project/'hf_cache/hub/models--Qwen--Qwen3-1.7B'
    if (cache/'refs/main').read_text().strip()!=revision:raise ValueError('Live model revision differs from pilot manifest')
    generation_path=cache/'snapshots'/revision/'generation_config.json';generation=json.loads(generation_path.read_text())
    eos=generation['eos_token_id'];eos=[eos] if isinstance(eos,int) else eos
    if not eos or any(type(t) is not int or t<0 for t in eos):raise ValueError('Invalid pinned EOS IDs')
    inputs=[]
    for row in tokens:
        record=indexed[key(row)];prov=record['prov'];problem=problems.get(row['problem_id'])
        if (prov['model_id'],prov['model_revision'],prov['quant_config'],prov['act_dtype'],prov['kv_dtype'])!=(MODEL,revision,'bf16','bfloat16','bfloat16'):
            raise ValueError('Pilot model/precision identity differs')
        if prov['sampling']!=SAMPLING or row['quant']!='bf16' or record['quant']!='bf16':raise ValueError('Pilot sampling/arm differs')
        ids=row['prompt_token_ids']
        if not ids or any(type(t) is not int or t<0 for t in ids) or record['prompt_tokens']!=len(ids):raise ValueError('Invalid pilot prompt tokens')
        if problem is None or problem.meta['dataset']!=row['dataset']:raise ValueError('Pilot gold identity missing')
        if list(format_prompt(problem,tokenizer,tokenize=True))!=ids:raise ValueError('Committed prompt differs from pinned question/template')
        inputs.append(dict(dataset=row['dataset'],problem_id=row['problem_id'],source_sample_idx=row['sample_idx'],
            source_seed=prov['seed'],prompt_token_ids=ids,gold_answer=problem.gold_answer,dataset_revision=problem.meta['revision']))
    if len({i['problem_id'] for i in inputs})!=len(inputs):raise ValueError('Expected one committed pilot observation per problem')
    entries=[]
    for repeat in range(samples_per_problem):
        for item in inputs:
            ident=fp([item['dataset'],item['problem_id'],item['source_sample_idx'],repeat])[:20]
            entries.append(dict(item,observation_id=ident,sample_idx=repeat,seed=observation_seed(item['source_seed'],repeat)))
    paths=[source/n for n in ('records.jsonl','tokens.jsonl','config.json','DONE')]+[generation_path,project/'hf_cache/qspec_manifest.json']
    result=dict(schema_version=1,model=MODEL,model_revision=revision,sampling=SAMPLING.copy(),eos_ids=sorted(set(eos)),
        source_run=str(source),source_files={str(p):file_sha(p) for p in paths},pilot_observations=len(inputs),
        unique_problems=len({i['problem_id'] for i in inputs}),samples_per_problem=samples_per_problem,entries=entries,
        prompt_policy='Verbatim committed pilot token IDs, revalidated against pinned question/gold/chat template',
        accuracy_policy='Fixed scored observation set across arms; filler completions excluded from primary accuracy',
        throughput_policy='Committed output tokens including EOS; report all-slot and scored goodput separately, including refill time',
        refill_policy='After scored observations assigned, cycle pilot fillers to maintain occupied slots until all scored observations terminate; report filler/tail work')
    result['fingerprint']=fp(result);return result


def trim_commit(tokens,*,eos_ids,remaining):
    """EOS wins when EOS and cap coincide; preserve terminal EOS in the committed output."""
    if type(remaining) is not int or remaining<=0:raise ValueError('Positive remaining cap required')
    if not tokens or any(type(t) is not int or t<0 for t in tokens):raise ValueError('Invalid committed token candidates')
    accepted=[]
    for token in tokens:
        accepted.append(token)
        if token in eos_ids:return accepted,'eos'
        if len(accepted)==remaining:return accepted,'cap'
    return accepted,'none'


def grade_completion(entry,output_ids,*,finish_reason,tokenizer):
    """Shared grader wrapper; call after the measured engine window."""
    from .grade import grade_answer
    if finish_reason not in ('eos','cap') or not output_ids or any(type(t) is not int or t<0 for t in output_ids):
        raise ValueError('Only complete, valid observations may be graded')
    text=tokenizer.decode(output_ids,skip_special_tokens=True)
    graded=grade_answer(entry['gold_answer'],text,truncated=finish_reason=='cap')
    return dict(observation_id=entry['observation_id'],problem_id=entry['problem_id'],dataset=entry['dataset'],
        sample_idx=entry['sample_idx'],seed=entry['seed'],total_tokens=len(output_ids),finished=finish_reason=='eos',
        truncated=finish_reason=='cap',correct=graded.correct,extracted_answer=graded.extracted_answer,grade_method=graded.method)


@dataclass
class RefillPool:
    """Deterministic full-slot input stream; request IDs never depend on the decoding arm."""
    entries:list
    batch:int
    next_scored:int=0
    next_filler:int=0
    completed:set=field(default_factory=set)
    active:dict=field(default_factory=dict)

    def __post_init__(self):
        if self.batch not in (4,8,16,24,32) or len(self.entries)<self.batch:raise ValueError('Enough scored observations for requested batch required')
        ids=[e['observation_id'] for e in self.entries]
        if len(ids)!=len(set(ids)):raise ValueError('Duplicate scored observation IDs')

    @property
    def done(self):return len(self.completed)==len(self.entries)

    def fill(self,slot):
        if type(slot) is not int or not 0<=slot<self.batch or slot in self.active or self.done:raise ValueError('Invalid/nonvacant refill slot')
        if self.next_scored<len(self.entries):
            item=dict(self.entries[self.next_scored],scored=True);self.next_scored+=1
        else:
            source=self.entries[self.next_filler%len(self.entries)];serial=self.next_filler;self.next_filler+=1
            item=dict(source,observation_id=f'filler-{serial:08d}',scored=False,
                seed=observation_seed(source['source_seed'],1000+serial))
        item['slot']=slot;self.active[slot]=item;return item

    def retire(self,slot):
        if slot not in self.active:raise ValueError('Cannot retire a vacant slot')
        item=self.active.pop(slot)
        if item['scored']:
            if item['observation_id'] in self.completed:raise ValueError('Scored observation completed twice')
            self.completed.add(item['observation_id'])
        return item
