"""Real scheduler harness: isolated bootstrap factors, canonical final state and device defaults."""
import copy,importlib.util,json
from pathlib import Path
import numpy as np
import pytest
import torch
from qspec_archive.bootstrap_factors import factor_specs,adapted_execute,FACTORS
from qspec_archive.pillar_controls import groups
from qspec_archive.prefix_controls import PROBES
from test_pillar_controls import fixture_inputs,native_harness,ROOT


def longer_inputs(tmp_path):
    records,scenes=fixture_inputs(tmp_path)
    for run,rows in records.items():
        lookup={r['entry']['observation_id']:r for r in rows}
        for i,r in enumerate(rows):
            length=49 if i==0 else 220 if i==1 else 31+i
            r['entry']['prompt_token_ids']=[(i+j)%13+1 for j in range(length)]
        for probe,scene in scenes[run].items():
            for row in scene['prediction_scenes']['4']['group']:
                P=len(lookup[row['id']]['entry']['prompt_token_ids']);row.update(P=P,kv=P+row['n']-1+8)
            order=[x['id'] for x in scene['prefill_scenes'][0]['group']];cursor={i:0 for i in order};steps=[]
            while cursor[probe]<len(lookup[probe]['entry']['prompt_token_ids']):
                active=[i for i in order if cursor[i]<len(lookup[i]['entry']['prompt_token_ids'])];batch=[]
                for i in active:
                    n=min(32,len(lookup[i]['entry']['prompt_token_ids'])-cursor[i]);batch.append(dict(id=i,kv=cursor[i],query_rows=n));cursor[i]+=n
                M=sum(r['query_rows'] for r in batch);eligible=[b for b in (8,72,256) if b>=M and (b-M)/M<1]
                steps.append(dict(group=batch,total_query_rows=M,graph_bank=min(eligible) if eligible else None,metadata_phase=len(steps)%2))
            scene['prefill_scenes']=steps
    return records,scenes


def test_factorial_uses_native_methods_and_identical_final_companions_pages(tmp_path,monkeypatch):
    records,scenes=longer_inputs(tmp_path);model,pool=native_harness(monkeypatch)
    spec=importlib.util.spec_from_file_location('bootstrap_frozen_worker_test',ROOT/'scripts/pillar_verify_worker.py')
    worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    root=tmp_path/'baseline';root.mkdir()
    config=dict(sampling={'temperature':.6,'top_k':20,'top_p':.95},shape={'num_attention_heads':4,'num_key_value_heads':2})
    plan=dict(fingerprint='baseline',controls=groups(records,scenes,32),native_plan=dict(config=config))
    worker.execute_groups(plan,root,model,pool,{})
    controls=factor_specs(plan,root)
    assert len(controls)==14 and sum(len(x['variants']) for x in controls)==28
    indexed={s['key']:s for s in controls}
    for probe in PROBES:
        key=probe+'_fix2_';base=indexed[key+'scene_replay'];peer=indexed[key+'phase0_c32_peers'];small=indexed[key+'phase0_c16']
        assert base['rows']==peer['rows']==small['rows']
        assert base['bootstrap_factor']['bootstrap_page_maps']==small['bootstrap_factor']['bootstrap_page_maps']
        a=base['bootstrap']['rows'];b=peer['bootstrap']['rows']
        assert next(r for r in a if r['observation_id']==probe)==next(r for r in b if r['observation_id']==probe)
        assert [len(r['prompt']) for r in a]==[len(r['prompt']) for r in b]
        assert all(x['prompt']!=y['prompt'] for x,y in zip(a,b) if x['observation_id']!=probe)
        assert all(r['metadata_phase']==0 for r in small['bootstrap']['expected_steps'])
        assert len(small['bootstrap']['expected_steps'])>len(base['bootstrap']['expected_steps'])
    def graph(**kwargs):
        model._registered=model.target;return model(**kwargs)
    model.target.graph_runners={256:[graph,graph]}
    out=tmp_path/'factors';out.mkdir();factor_plan=dict(plan,fingerprint='factors',controls=controls)
    with torch.device('meta'):reports=adapted_execute(worker.execute_groups)(factor_plan,out,model,pool,{})
    assert len(reports)==14 and pool.num_free_pages==pool.capacity
    for probe in PROBES:
        subset=[r for r in reports if r['control']['probe']==probe];base=subset[0]
        baseline=next(s for s in plan['controls'] if s['key']==probe+'_fix2')
        with np.load(root/baseline['key']/'held_prefix.npz') as f:canonical=f['kv'].copy();canonical_pages=f['pages'].copy()
        slot=baseline['probe_index'];lo=sum(len(r['prefix']) for r in baseline['rows'][:slot]);n=len(baseline['rows'][slot]['prefix'])
        for r in subset:
            assert all(r['bootstrap_factor_audit'].values())
            with np.load(out/r['control']['key']/'held_prefix.npz') as f:
                assert np.array_equal(f['pages'],canonical_pages)
                assert np.array_equal(f['kv'][:,:lo],canonical[:,:lo]) and np.array_equal(f['kv'][:,lo+n:],canonical[:,lo+n:])
                if r['control']['bootstrap_factor']['swap_group']:
                    other=next(s for s in plan['controls'] if s['key']==probe+'_fix1');j=other['probe_index'];start=sum(len(x['prefix']) for x in other['rows'][:j])
                    with np.load(root/other['key']/'held_prefix.npz') as g:assert np.array_equal(f['kv'][:,lo:lo+n],g['kv'][:,start:start+n])
            v=r['variants'][0];b=base['variants'][0]
            assert v['execution']['geometry']==b['execution']['geometry']
            assert [x['pages'] for x in v['execution']['requests']]==[x['pages'] for x in b['execution']['requests']]
    # Checkpoints remain re-entrant under the private adapter too.
    before=model.calls;adapted_execute(worker.execute_groups)(factor_plan,out,model,pool,{})
    assert model.calls==before


def test_private_adapter_refuses_unrecognized_frozen_source(monkeypatch):
    import qspec_archive.bootstrap_factors as factors
    monkeypatch.setattr(factors.inspect,'getsource',lambda f:'def execute_groups():\n    pass\n')
    with pytest.raises(ValueError,match='no longer matches'):adapted_execute(lambda:None)
