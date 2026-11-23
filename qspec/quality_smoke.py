"""CPU-only quality-smoke accounting and paired problem-cluster bootstrap.

A smoke detects glaring regressions only. Neither a CI covering zero/one nor a
small observed difference is an equivalence test or proof of exact sampling.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import statistics
import numpy as np

PROJECT=Path(__file__).resolve().parents[2]
NOTICE='Smoke: detects glaring regressions only; confidence intervals are descriptive, not an equivalence or exactness test.'
METRICS=('accuracy','capped_length','truncation','has_think_end')


def stable(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def eos_ids(cfg):
    value=cfg.get('eos_ids',cfg.get('eos'))
    if isinstance(value,int):value=[value]
    if value=='generation_config.eos_token_id':
        path=PROJECT/'hf_cache/hub'/('models--'+cfg['model'].replace('/','--'))/'snapshots'/cfg['model_revision']/'generation_config.json'
        value=json.loads(path.read_text())['eos_token_id']
        if isinstance(value,int):value=[value]
    if not isinstance(value,list) or not value or any(type(x)!=int for x in value):
        raise ValueError('Actual EOS ids or a cached pinned generation-config EOS contract required')
    return sorted(set(value))


def protocol(cfg,dataset):
    sampling=cfg['sampling']
    family='MATH-500' if dataset=='math500' else ('AIME-2024' if dataset=='aime2024' else
           'AIME-2025' if dataset in ('aime2025-i','aime2025-ii','aime2025') else dataset)
    return dict(benchmark=family,model=cfg['model'],model_revision=cfg['model_revision'],
        cap=cfg['max_new_tokens'],sampling=sampling,eos_ids=eos_ids(cfg),seed=cfg['seed'],
        parent_config_fingerprint=cfg['traces_config_fingerprint'],backend=cfg.get('backend','hf'),
        engine_version=cfg.get('engine_version',cfg.get('versions',{}).get('transformers','unspecified')),
        act_dtype=cfg.get('act_dtype','bfloat16'),kv_dtype=cfg.get('kv_dtype','bfloat16'))


def setting(cfg):
    name=cfg['draft'];bits=cfg['bits']
    if name not in ('target','sparse','quant','combined'):raise ValueError('Unknown smoke arm')
    if name in ('target','sparse') and bits!='bf16':raise ValueError('Target/sparse must use BF16 weights')
    return dict(arm=name,bits=bits,k=cfg['k'] if name!='target' else None,
        budget=cfg['budget'] if name in ('sparse','combined') else 1.0,
        min_budget=cfg['min_budget'] if name in ('sparse','combined') else None,
        quant_fingerprint=cfg.get('quant_fingerprint') if name in ('quant','combined') else None)


def validate(row,cfg):
    arm=setting(cfg)
    sample=row.get('sample',row.get('sample_idx'))
    if type(sample)!=int or sample<0 or sample>=cfg['samples']:raise ValueError('Invalid sample index')
    wanted=cfg['problem_ids'].split(',') if isinstance(cfg['problem_ids'],str) else cfg['problem_ids']
    if row['problem_id'] not in wanted:raise ValueError('Unexpected problem identity')
    if row['arm']!=arm['arm'] or row['bits']!=arm['bits']:raise ValueError('Observation/run arm mismatch')
    tokens=row['tokens'];n=row['total_tokens'];cap=cfg['max_new_tokens'];eos=set(eos_ids(cfg))
    if 'eos' in row and set(row['eos'])!=eos:raise ValueError('Observation/config EOS mismatch')
    if 'model_revision' in row and row['model_revision']!=cfg['model_revision']:raise ValueError('Observation revision mismatch')
    if type(n)!=int or not 0<n<=cap or len(tokens)!=n or any(type(t)!=int for t in tokens):
        raise ValueError('Invalid capped token accounting')
    for key in ('correct','truncated','has_think_end'):
        if type(row[key])!=bool:raise ValueError(f'{key} must be Boolean')
    if row['terminal'] not in ('eos','cap') or row['truncated']!=(row['terminal']=='cap'):
        raise ValueError('Invalid stop/truncation flags')
    if any(t in eos for t in tokens[:-1]):raise ValueError('Tokens follow a terminal EOS')
    if row['truncated']:
        if n!=cap or row['correct'] or tokens[-1] in eos:raise ValueError('Invalid truncated observation')
    elif tokens[-1] not in eos:raise ValueError('EOS stop without an EOS token')
    if row['arm']=='target':
        if row['n_rounds']!=0:raise ValueError('Target-only observation has speculative rounds')
    elif row['n_rounds']<1 or not 1<=row['mean_R']<=cfg['k']+1 or abs(row['mean_R']*row['n_rounds']-n)>1e-6:
        raise ValueError('Speculative round/token accounting mismatch')
    return sample


def read_runs(paths,allow_missing=False):
    observations=[];coverage=[];seen={};duplicates=0
    for raw in paths:
        path=Path(raw);config_path=path/'run_config.json'
        if not config_path.exists():
            if not allow_missing:raise FileNotFoundError(config_path)
            coverage.append(dict(path=str(path),status='missing_config',samples=0));continue
        cfg=json.loads(config_path.read_text())
        if cfg['samples']<1 or cfg['max_new_tokens']<1:raise ValueError('Positive repeats/cap required')
        ids=cfg['problem_ids'].split(',') if isinstance(cfg['problem_ids'],str) else cfg['problem_ids']
        if not ids or len(set(ids))!=len(ids):raise ValueError('Nonempty unique problem identities required')
        expected={(p,i) for p in ids for i in range(cfg['samples'])};found=set()
        for file in sorted((path/'samples').glob('*.json')):
            row=json.loads(file.read_text());sample=validate(row,cfg);key=(row['problem_id'],sample)
            if key in found:raise ValueError('Duplicate observation inside a run')
            found.add(key)
            group=protocol(cfg,row['dataset']);arm=setting(cfg)
            identity=(stable(group),stable(arm),*key)
            if identity in seen:
                if seen[identity]!=row:raise ValueError('Conflicting duplicate observation across runs')
                duplicates+=1;continue
            seen[identity]=row
            observations.append(dict(row=row,sample=sample,protocol=group,setting=arm))
        if (path/'DONE').exists() and found!=expected:raise ValueError('DONE run has incomplete observation coverage')
        coverage.append(dict(path=str(path),status='complete' if (path/'DONE').exists() else 'in_progress',
            samples=len(found),expected_samples=len(expected),missing=[dict(problem_id=p,sample=i) for p,i in sorted(expected-found)]))
    return observations,dict(inputs=coverage,identical_duplicates_ignored=duplicates)


def values(row):
    return np.array([float(row['correct']),float(row['total_tokens']),float(row['truncated']),float(row['has_think_end'])])


def describe(rows):
    v=np.array([values(x['row']) for x in rows]);means=v.mean(0)
    return dict(n_samples=len(rows),n_problems=len({x['row']['problem_id'] for x in rows}),
        estimator='sample-weighted descriptive statistics; comparisons use matched equal-weighted problem means',
        accuracy=float(means[0]),capped_length=dict(mean=float(means[1]),median=float(np.median(v[:,1]))),
        truncation_rate=float(means[2]),has_think_end_rate=float(means[3]))


def compare(rows,target,*,n_bootstrap,seed):
    a={(x['row']['problem_id'],x['sample']):x['row'] for x in rows}
    b={(x['row']['problem_id'],x['sample']):x['row'] for x in target}
    shared=sorted(a.keys() & b.keys());pids=sorted({p for p,i in shared})
    for key in shared:
        if a[key].get('trace_hash')!=b[key].get('trace_hash'):
            raise ValueError('Matched observations use different source traces')
    result=dict(n_paired_problems=len(pids),n_paired_samples=len(shared),
        arm_only_samples=[dict(problem_id=p,sample=i) for p,i in sorted(a.keys()-b.keys())],
        target_only_samples=[dict(problem_id=p,sample=i) for p,i in sorted(b.keys()-a.keys())],
        estimator='equal-weighted problem means over matched sample indices; resample whole problems with repeats together',
        status='descriptive_smoke_only' if pids else 'no_paired_samples',metrics={})
    if not pids:return result
    av=[];bv=[]
    for p in pids:
        keys=[k for k in shared if k[0]==p]
        av.append(np.array([values(a[k]) for k in keys]).mean(0))
        bv.append(np.array([values(b[k]) for k in keys]).mean(0))
    av=np.array(av);bv=np.array(bv);diff=av-bv;ratio=av[:,1]/bv[:,1]
    if len(pids)>1:
        rng=np.random.default_rng(seed);ix=rng.integers(0,len(pids),(n_bootstrap,len(pids)))
        bs=diff[ix].mean(1);br=ratio[ix].mean(1)
    for col,name in enumerate(METRICS):
        result['metrics'][name]=dict(difference=float(diff[:,col].mean()),
            ci95=np.quantile(bs[:,col],[.025,.975]).tolist() if len(pids)>1 else None)
    result['metrics']['capped_length']['paired_ratio']=float(ratio.mean())
    result['metrics']['capped_length']['paired_ratio_ci95']=np.quantile(br,[.025,.975]).tolist() if len(pids)>1 else None
    result['metrics']['capped_length']['ratio_of_total_paired_tokens']=sum(a[k]['total_tokens'] for k in shared)/sum(b[k]['total_tokens'] for k in shared)
    result['ci_status']='available_low_power_smoke' if len(pids)>1 else 'insufficient_problems'
    return result


def analyze(observations,*,n_bootstrap=5000,seed=20261122):
    if n_bootstrap<1:raise ValueError('Positive bootstrap sample count required')
    groups={}
    for x in observations:
        key=stable(x['protocol']);groups.setdefault(key,{}).setdefault(stable(x['setting']),[]).append(x)
    output=[]
    for gkey,arms in sorted(groups.items()):
        targets=[rows for rows in arms.values() if rows[0]['setting']['arm']=='target']
        if len(targets)>1:raise ValueError('Ambiguous target settings')
        baseline=targets[0] if targets else []
        settings=[]
        for akey,rows in sorted(arms.items()):
            entry=dict(setting=json.loads(akey),statistics=describe(rows),comparison_to_target=None)
            if rows[0]['setting']['arm']!='target':
                group_seed=(seed+int(hashlib.sha256((gkey+akey).encode()).hexdigest()[:8],16))%(2**32)
                entry['comparison_to_target']=compare(rows,baseline,n_bootstrap=n_bootstrap,seed=group_seed) if baseline else dict(status='missing_compatible_target')
            settings.append(entry)
        output.append(dict(protocol=json.loads(gkey),arms=settings))
    return dict(notice=NOTICE,status='measurements_available' if observations else 'pending',
        bootstrap=dict(samples=n_bootstrap,seed=seed,unit='problem; matched repeated samples kept together'),groups=output)


def markdown(result):
    lines=['# Quality smoke', '',result['notice'],'',
        'Differences/ratios use matched problem/sample observations. CIs covering zero or one do not establish equivalence.', '']
    if not result['groups']:lines+=['Pending: no completed atomic observations.','']
    for g in result['groups']:
        p=g['protocol'];lines += [f"## {p['benchmark']} — {p['model']} — cap {p['cap']}", '',
          '| Arm | Samples/problems | Accuracy | Mean/median capped length | Truncated | Has </think> | Paired length ratio [95% CI] |',
          '|---|---:|---:|---:|---:|---:|---|']
        for a in g['arms']:
            st=a['statistics'];c=a['comparison_to_target'];label=a['setting']['arm']+':'+a['setting']['bits']
            value='target reference' if c is None else c['status']
            if c and c.get('metrics'):
                v=c['metrics']['capped_length'];ci=v['paired_ratio_ci95']
                value=f"{v['paired_ratio']:.3f} "+(f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else '(CI unavailable)')+f"; n={c['n_paired_problems']}"
            lines.append(f"| {label} | {st['n_samples']}/{st['n_problems']} | {st['accuracy']:.1%} | {st['capped_length']['mean']:.1f}/{st['capped_length']['median']:.1f} | {st['truncation_rate']:.1%} | {st['has_think_end_rate']:.1%} | {value} |")
        lines+=['','Paired effects (arm minus target; rates in percentage points, lengths in tokens):','',
          '| Arm | Accuracy delta [95% CI] | Length delta [95% CI] | Truncation delta [95% CI] | Thinking-end delta [95% CI] |',
          '|---|---:|---:|---:|---:|']
        for a in g['arms']:
            c=a['comparison_to_target']
            if not c or not c.get('metrics'):continue
            effects=[]
            for name in METRICS:
                v=c['metrics'][name];scale=1 if name=='capped_length' else 100;ci=v['ci95']
                effects.append(f"{v['difference']*scale:.2f} "+(f"[{ci[0]*scale:.2f}, {ci[1]*scale:.2f}]" if ci else '(CI unavailable)'))
            lines.append('| '+a['setting']['arm']+':'+a['setting']['bits']+' | '+' | '.join(effects)+' |')
        lines+=['','Full settings, unmatched coverage and the secondary ratio of paired token totals are in summary.json.','']
    lines+=['## Input coverage','']
    for x in result.get('coverage',{}).get('inputs',[]):
        lines.append(f"- {x['path']}: {x['status']}, {x['samples']}/{x.get('expected_samples','?')} samples")
    return '\n'.join(lines)+'\n'
