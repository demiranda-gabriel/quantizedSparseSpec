"""Cohort/seed/gold invariants when changing the pinned tokenizer/model."""
import copy
from types import SimpleNamespace as NS
import pytest
from qspec.real_workload import fp,SAMPLING
from qspec.real_workload_8b import retokenize,capacity_requirement


def fixture():
    entries=[dict(observation_id=f'obs{i}',problem_id='p',dataset='math500',gold_answer='5',dataset_revision='datasetpin',
        seed=100+i,sample_idx=i,prompt_token_ids=[1,2],source_seed=100) for i in range(2)]
    source=dict(model='Qwen/Qwen3-1.7B',model_revision='oldpin',sampling=SAMPLING.copy(),entries=entries,
        source_files={'source':'sha'},eos_ids=[3])
    source['fingerprint']=fp(source)
    problems={'p':NS(gold_answer='5',meta={'revision':'datasetpin'})}
    return source,problems


def test_retokenization_preserves_cohort_seeds_gold_and_source_data():
    source,problems=fixture();saved=copy.deepcopy(source);calls=[]
    def format_tokens(p):calls.append(p);return [7,8,9]
    result=retokenize(source,revision='8bpin',eos_ids=[4,3,4],problems=problems,
        format_tokens=format_tokens,tokenizer_files={'tokenizer':'newsha'})
    assert source==saved and len(calls)==1 and result['model']=='Qwen/Qwen3-8B'
    assert result['source_workload_fingerprint']==source['fingerprint'] and result['eos_ids']==[3,4]
    assert result['retokenization']['identical_1p7b_prompt_ids']==0
    for a,b in zip(source['entries'],result['entries']):
        assert {k:v for k,v in a.items() if k!='prompt_token_ids'}=={k:v for k,v in b.items() if k!='prompt_token_ids'}
        assert b['prompt_token_ids']==[7,8,9]
    assert fp({k:v for k,v in result.items() if k!='fingerprint'})==result['fingerprint']


@pytest.mark.parametrize('mutation',['fingerprint','gold','dataset','tokens','eos'])
def test_retokenization_rejects_identity_and_token_corruption(mutation):
    source,problems=fixture();tokens=[1,2];eos=[3]
    if mutation=='fingerprint':source['entries'][0]['seed']=9
    elif mutation=='gold':problems['p'].gold_answer='6'
    elif mutation=='dataset':problems['p'].meta['revision']='different'
    elif mutation=='tokens':tokens=[-1]
    else:eos=[]
    with pytest.raises(ValueError):retokenize(source,revision='pin',eos_ids=eos,problems=problems,
        format_tokens=lambda p:tokens,tokenizer_files={})


def test_40gb_8b_cap4096_fits_conservative_matched_pool_but_b16_8192_does_not():
    shape=dict(num_hidden_layers=36,num_key_value_heads=8,head_dim=128)
    pool=int((42405855232*.85-25331591168)/147456)
    small=capacity_requirement(shape,16,4,249,4096)
    assert small['bytes_per_token']==147456 and small['worst_case_pages']<pool
    assert capacity_requirement(shape,16,4,249,8192)['worst_case_pages']>pool
    assert capacity_requirement(shape,8,4,249,8192)['worst_case_pages']<pool
