"""P2.9 committed-input identities, matched repeated observations and retirement/refill rules."""
import copy
import json
from pathlib import Path
import pytest
from qspec.data import Problem
from qspec.real_workload import MODEL,SAMPLING,RefillPool,build_workload,grade_completion,observation_seed,trim_commit


def write(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
def jsonl(path,rows):path.write_text(''.join(json.dumps(r)+'\n' for r in rows))


class Tokenizer:
    def __init__(self,ids):self.ids=ids
    def apply_chat_template(self,messages,**kwargs):return self.ids[messages[0]['content'].split('\n\n')[0]]
    def decode(self,ids,**kwargs):return r'\boxed{7}'


@pytest.fixture
def pilot(tmp_path):
    source=tmp_path/'results/A/pilot_vllm_bf16';source.mkdir(parents=True)
    write(tmp_path/'hf_cache/qspec_manifest.json',dict(models={MODEL:dict(revision='fixture_model_revision')}))
    cache=tmp_path/'hf_cache/hub/models--Qwen--Qwen3-1.7B';(cache/'refs').mkdir(parents=True)
    (cache/'refs/main').write_text('fixture_model_revision')
    write(cache/'snapshots/fixture_model_revision/generation_config.json',dict(eos_token_id=[7,9]))
    records=[];tokens=[];problems={};ids={}
    for i in range(8):
        name=f'math500:{i}';question=f'q{i}';ids[question]=[1,20+i,3]
        problems[name]=Problem(name,question,'7',dict(dataset='math500',revision='fixture_dataset_revision'))
        record=dict(dataset='math500',problem_id=name,sample_idx=0,quant='bf16',prompt_tokens=3,
            prov=dict(model_id=MODEL,model_revision='fixture_model_revision',quant_config='bf16',act_dtype='bfloat16',
                kv_dtype='bfloat16',sampling=SAMPLING.copy(),seed=42+i))
        records.append(record);tokens.append(dict(dataset='math500',problem_id=name,sample_idx=0,quant='bf16',prompt_token_ids=ids[question],output_token_ids=[2]))
    jsonl(source/'records.jsonl',records);jsonl(source/'tokens.jsonl',tokens);write(source/'config.json',{});(source/'DONE').write_text('ok\n')
    return tmp_path,source,records,tokens,problems,Tokenizer(ids)


def make(pilot,**kwargs):
    project,source,_,_,problems,tokenizer=pilot
    return build_workload(project,source=source,problems=problems,tokenizer=tokenizer,**kwargs)


def test_exact_committed_prompts_and_seeds_repeat_without_cross_arm_drift(pilot):
    a=make(pilot);b=make(pilot)
    assert a==b and a['fingerprint']==b['fingerprint'] and len(a['entries'])==16
    assert a['eos_ids']==[7,9] and a['sampling']==SAMPLING
    assert len({r['observation_id'] for r in a['entries']})==16
    for first,second in zip(a['entries'][:8],a['entries'][8:]):
        assert first['prompt_token_ids']==second['prompt_token_ids'] and first['seed']==first['source_seed']
        assert first['seed']!=second['seed'] and first['gold_answer']==second['gold_answer']=='7'
    with pytest.raises(ValueError):RefillPool(a['entries'],32)


@pytest.mark.parametrize('corruption',['missing_done','partial_jsonl','duplicate','sampling','tokens','gold'])
def test_uncommitted_or_mismatched_inputs_fail_closed(pilot,corruption):
    _,source,records,tokens,problems,_=pilot
    if corruption=='missing_done':(source/'DONE').unlink()
    elif corruption=='partial_jsonl':(source/'tokens.jsonl').write_text((source/'tokens.jsonl').read_text().rstrip())
    elif corruption=='duplicate':jsonl(source/'tokens.jsonl',tokens+[tokens[0]])
    elif corruption=='sampling':records[0]['prov']['sampling']['temperature']=0.;jsonl(source/'records.jsonl',records)
    elif corruption=='tokens':tokens[0]['prompt_token_ids']=[4,5,6];jsonl(source/'tokens.jsonl',tokens)
    else:problems.pop(records[0]['problem_id'])
    with pytest.raises(ValueError):make(pilot)


@pytest.mark.parametrize('tokens,remaining,expected,reason',[
    ([2,7,3],10,[2,7],'eos'),([2,7],2,[2,7],'eos'),([2,3,4],2,[2,3],'cap'),([2,3],10,[2,3],'none')])
def test_eos_is_inclusive_and_cap_never_overshoots(tokens,remaining,expected,reason):
    assert trim_commit(tokens,eos_ids=[7,9],remaining=remaining)==(expected,reason)


def test_full_slot_refill_preserves_fixed_scored_set_and_labels_fillers(pilot):
    workload=make(pilot);pool=RefillPool(workload['entries'],8)
    for slot in range(8):assert pool.fill(slot)['scored']
    for slot in range(8):pool.retire(slot);assert pool.fill(slot)['scored']
    first=pool.retire(0);filler=pool.fill(0)
    assert first['scored'] and not filler['scored'] and filler['observation_id'].startswith('filler-')
    assert len(pool.active)==8 and not pool.done
    pool.retire(0);assert not pool.done
    for slot in range(1,8):pool.retire(slot)
    assert pool.done and len(pool.completed)==16
    with pytest.raises(ValueError):pool.fill(0)


@pytest.mark.parametrize('batch',[4,8])
def test_filler_seed_and_identity_are_deterministic_for_matched_arms(pilot,batch):
    entries=make(pilot,samples_per_problem=1)['entries'];pools=[RefillPool(copy.deepcopy(entries),batch) for _ in range(2)]
    for pool in pools:
        for slot in range(batch):pool.fill(slot)
        for _ in range(len(entries)-batch):
            pool.retire(0);pool.fill(0)
        pool.retire(0)
    a,b=[pool.fill(0) for pool in pools]
    assert a==b and not a['scored'] and a['seed']!=entries[0]['seed']


def test_shared_grader_counts_capped_outputs_as_truncated(pilot):
    entry=make(pilot)['entries'][0];tokenizer=pilot[-1]
    result=grade_completion(entry,[2,7],finish_reason='eos',tokenizer=tokenizer)
    assert result['correct'] and result['finished'] and not result['truncated']
    capped=grade_completion(entry,[2,3],finish_reason='cap',tokenizer=tokenizer)
    assert not capped['correct'] and capped['truncated'] and capped['grade_method']=='truncated'
    with pytest.raises(ValueError):grade_completion(entry,[2],finish_reason='none',tokenizer=tokenizer)
