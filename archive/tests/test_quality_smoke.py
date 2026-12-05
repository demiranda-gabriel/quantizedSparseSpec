import json
import math
from pathlib import Path
import subprocess
import sys
import pytest
from qspec_archive.quality_smoke import analyze,read_runs,protocol,setting,markdown,NOTICE


def config(**kw):
    return dict(model='test',model_revision='pinned',draft='target',bits='bf16',k=8,budget=.05,min_budget=128,
      max_new_tokens=100,seed=7,problem_ids='p1,p2',samples=2,eos=[2],sampling=dict(temperature=.6,top_k=20,top_p=.95),
      traces_config_fingerprint='parent',**kw)


def row(cfg,pid='p1',sample=0,length=10,correct=True,truncated=False,closed=True):
    spec=cfg['draft']!='target';nround=math.ceil(length/9) if spec else 0
    return dict(problem_id=pid,dataset='math500',sample=sample,arm=cfg['draft'],bits=cfg['bits'],
      derived_seed=sample,total_tokens=length,tokens=[3]*(length-1)+([3] if truncated else [2]),
      correct=correct,truncated=truncated,terminal='cap' if truncated else 'eos',has_think_end=closed,
      n_rounds=nround,mean_R=length/nround if spec else None,seconds=1.)


def observation(cfg,**kw):
    r=row(cfg,**kw)
    return dict(row=r,sample=r['sample'],protocol=protocol(cfg,r['dataset']),setting=setting(cfg))


def comparison(out):
    return next(a['comparison_to_target'] for g in out['groups'] for a in g['arms'] if a['setting']['arm']!='target')


def test_metrics_keep_capped_incorrect_samples_and_pair_repeats():
    t=config();a=config();a.update(draft='combined',bits='w4')
    rows=[]
    for p in ('p1','p2'):
        for rep in range(2):
            rows += [observation(t,pid=p,sample=rep,length=50),observation(a,pid=p,sample=rep,length=100,
                       correct=False,truncated=True,closed=False)]
    out=analyze(rows,n_bootstrap=100);c=comparison(out)
    assert c['n_paired_problems']==2 and c['n_paired_samples']==4
    assert c['metrics']['accuracy']==dict(difference=-1.,ci95=[-1.,-1.])
    assert c['metrics']['truncation']['difference']==1.
    assert c['metrics']['has_think_end']['difference']==-1.
    assert c['metrics']['capped_length']['paired_ratio_ci95']==[2.,2.]
    assert 'equivalence' in NOTICE and 'zero or one do not establish equivalence' in markdown(out)
    assert 'passed' not in c and 'equivalent' not in c


def test_bootstrap_is_by_problem_not_repeated_observation():
    t=config();a=config();a.update(draft='sparse')
    def run(n):
        return analyze([observation(c,pid=p,sample=r,length=l) for r in range(n)
            for p,c,l in [('p1',t,10),('p1',a,20),('p2',t,10),('p2',a,10)]],n_bootstrap=1000)
    x=comparison(run(2));y=comparison(run(20))
    assert x['metrics']==y['metrics']
    assert x['metrics']['capped_length']['paired_ratio_ci95']==[1.,2.]
    assert y['n_paired_samples']==40 and y['n_paired_problems']==2


def test_pair_only_matched_sample_indices_and_expose_missing():
    t=config();a=config();a.update(draft='sparse')
    out=analyze([observation(t),observation(t,sample=1,length=80),observation(a,length=20),
                 observation(a,pid='p2')],n_bootstrap=20)
    c=comparison(out)
    assert c['n_paired_samples']==1 and c['n_paired_problems']==1
    assert c['metrics']['capped_length']['paired_ratio']==2.
    assert c['metrics']['capped_length']['paired_ratio_ci95'] is None
    assert len(c['target_only_samples'])==len(c['arm_only_samples'])==1


@pytest.mark.parametrize('change',[{'max_new_tokens':200},{'model_revision':'other'},{'eos':[4]},{'traces_config_fingerprint':'other'}])
def test_incompatible_protocol_never_shares_target(change):
    t=config();a=config();a.update(draft='sparse',**change)
    out=analyze([observation(t),observation(a)])
    assert comparison(out)['status']=='missing_compatible_target'


def write_run(path,cfg,rows,done=False):
    (path/'samples').mkdir(parents=True)
    (path/'run_config.json').write_text(json.dumps(cfg))
    for i,r in enumerate(rows):(path/'samples'/f'{i}.json').write_text(json.dumps(r))
    if done:(path/'DONE').touch()


def test_reader_coverage_and_atomic_temporary_files(tmp_path):
    cfg=config();r=tmp_path/'target';write_run(r,cfg,[row(cfg)])
    (r/'samples/inflight.json.tmp1').write_text('bad')
    obs,cov=read_runs([r,tmp_path/'missing'],allow_missing=True)
    assert len(obs)==1 and len(cov['inputs'][0]['missing'])==3
    assert cov['inputs'][1]['status']=='missing_config'
    (r/'DONE').touch()
    with pytest.raises(ValueError,match='DONE'):read_runs([r])


@pytest.mark.parametrize('change',[{'total_tokens':3},{'terminal':'rounds'},{'correct':1},{'truncated':True},
                                  {'tokens':[2]*10},{'arm':'sparse'},{'sample':9}])
def test_reader_rejects_invalid_observation(tmp_path,change):
    cfg=config();r=row(cfg);r.update(change);write_run(tmp_path,cfg,[r])
    with pytest.raises(ValueError):read_runs([tmp_path])


def test_duplicate_runs_deduplicate_or_fail_on_conflict(tmp_path):
    cfg=config();r=row(cfg)
    write_run(tmp_path/'one',cfg,[r]);write_run(tmp_path/'two',cfg,[r])
    obs,cov=read_runs([tmp_path/'one',tmp_path/'two'])
    assert len(obs)==1 and cov['identical_duplicates_ignored']==1
    r['seconds']=2.;(tmp_path/'two/samples/0.json').write_text(json.dumps(r))
    with pytest.raises(ValueError,match='Conflicting'):read_runs([tmp_path/'one',tmp_path/'two'])


def test_cli_pending_outputs_and_strict_json(tmp_path):
    script=Path(__file__).resolve().parents[1]/'scripts/analyze_quality_smoke.py'
    subprocess.run([sys.executable,str(script),'--runs',str(tmp_path/'notyet'),'--allow-missing','--out',str(tmp_path/'out')],check=True)
    result=json.loads((tmp_path/'out/summary.json').read_text(),parse_constant=lambda x:pytest.fail(x))
    assert result['status']=='pending' and result['groups']==[]
    assert 'glaring regressions only' in (tmp_path/'out/summary.md').read_text()


def test_complete_atomic_runs_and_source_metadata_validation(tmp_path):
    t=config();t['samples']=1
    a=dict(t,draft='sparse')
    for name,cfg,length in [('target',t,10),('sparse',a,20)]:
        rows=[row(cfg,pid=p,length=length) for p in ('p1','p2')]
        for r in rows:r.update(eos=[2],model_revision='pinned',trace_hash='source')
        write_run(tmp_path/name,cfg,rows,done=True)
    observations,cov=read_runs([tmp_path/'target',tmp_path/'sparse'])
    assert all(x['status']=='complete' for x in cov['inputs'])
    assert comparison(analyze(observations,n_bootstrap=50))['metrics']['capped_length']['paired_ratio']==2.
    observations[-1]['row']['trace_hash']='changed'
    with pytest.raises(ValueError,match='different source'):analyze(observations)
    bad=row(a);bad['eos']=[5]
    (tmp_path/'sparse/samples/0.json').write_text(json.dumps(bad))
    with pytest.raises(ValueError,match='EOS mismatch'):read_runs([tmp_path/'sparse'])
