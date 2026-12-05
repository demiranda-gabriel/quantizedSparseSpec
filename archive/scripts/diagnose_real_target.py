"""Raw native/HF BF16/FP32 diagnostic; model loading happens only on a GPU worker."""
from __future__ import annotations
import argparse,json,os,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.real_workload import fp
from qspec.sparsespec_build import assert_compute_node,build_environment
from qspec.w4_overlay import digest


def make_plan(run):
    unit=run/'b8_bf16_full';result=json.loads((unit/'result.json').read_text());native=json.loads((run/'plan.json').read_text())
    if result['status']!='measured' or result['fingerprint']!=native['fingerprint']:raise ValueError('Require completed full baseline')
    records=[json.loads(s) for s in (unit/'records.jsonl').read_text().splitlines() if s]
    if digest(unit/'records.jsonl')!=result['records_sha256']:raise ValueError('Changed source records')
    for r in records:
        if digest(r['target_support_file'])!=r['target_support_sha256']:raise ValueError('Changed source target support')
    teacher=run/'exactness/b8_bf16_full';tr=json.loads((teacher/'result.json').read_text())
    if tr['status']!='FAIL':raise ValueError('Diagnostic requires the retained HF failure')
    goals={};details=[]
    for record in records:
        ident=record['entry']['observation_id'];r=json.loads((teacher/(ident+'.json')).read_text())
        if len(r['first_bad_token_indices'])!=r['failed_tokens']:raise ValueError('Missing failing-row indices; expand diagnosis before replay')
        metrics={m['output_index']:m for m in r['first_bad_metrics']}
        for index in r['first_bad_token_indices']:goals[(ident,index)]=dict(failed_hf=True,control=False,original_hf_metrics=metrics[index])
        details.extend((m['total_variation'],ident,m['output_index']) for m in r['first_bad_metrics'])
    if len(goals)!=tr['failed_tokens']:raise ValueError('Failing-row coverage differs')
    controls=[(ident,index) for _,ident,index in sorted(details,reverse=True)[:3]]
    first=records[0]['entry']['observation_id'];controls += [(first,0),(first,8),(first,59)]
    common=next((r['entry']['observation_id'] for r in records if r['entry']['observation_id'].startswith('86b7fc20')),None)
    if common:controls.append((common,4))
    for key in controls:goals.setdefault(key,dict(failed_hf=False,control=False,original_hf_metrics=None))['control']=True
    goals=[dict(observation_id=ident,output_index=index,key=f'g{i:04d}',**flags) for i,((ident,index),flags) in enumerate(sorted(goals.items()))]
    sources=['scripts/diagnose_real_target.py','scripts/diagnose_real_target_worker.py','qspec/target_gap.py','qspec/spec.py']
    paths=[run/'plan.json',unit/'result.json',unit/'records.jsonl',teacher/'plan.json',teacher/'result.json',*[Path(r['target_support_file']) for r in records]]
    plan=dict(run=str(run),native_plan=native,records=records,goals=goals,full_arm_failed_rows=tr['failed_tokens'],
        reference=dict(dtype='float32',attention='eager',tf32=False,weights='Stored BF16 checkpoint cast to FP32; not unknown pre-training weights'),
        replay_bound=dict(max_probability_error=1e-6,rule='All captured native warped rows must reproduce stored supports before amplification fraction is interpreted'),
        variants=['native_async','native_clean_b1','hf_bf16_sdpa_c64','hf_bf16_sdpa_c1','hf_bf16_eager_c64','hf_fp32_eager_c64'],
        source_hashes={n:digest(PROJECT/'code'/n) for n in sources},input_hashes={str(p):digest(p) for p in paths},
        scope='DIAGNOSTIC_ONLY; HF gate retained FAIL; no same-engine gate adoption or tolerance adjustment')
    plan['fingerprint']=fp(plan);return plan


def summarize(plan,out):
    import numpy as np
    from qspec_archive.target_gap import raw_comparison,cutoff_info,distance
    native=np.load(out/'native/logits.npz');hf=np.load(out/'hf/logits.npz');comparisons=[];below=0;reproduced=0;hf_reproduced=0
    nr=json.loads((out/'native/result.json').read_text());hr=json.loads((out/'hf/result.json').read_text())
    if nr['fingerprint']!=plan['fingerprint'] or hr['fingerprint']!=plan['fingerprint']:raise ValueError('Mixed raw diagnostic output')
    for g in plan['goals']:
        key=g['key'];row=dict(g,comparisons={})
        a=native[key+'_native_async_raw'];pa=native[key+'_native_async_p'];b=hf[key+'_hf_bf16_sdpa_c64_raw'];pb=hf[key+'_hf_bf16_sdpa_c64_p']
        row['comparisons']['native_vs_hf_bf16']=raw_comparison(a,b,pa,pb)
        rep=nr['replay'][key];row['replay']=rep
        if g['failed_hf']:
            reproduced+=rep['max_abs']<=plan['replay_bound']['max_probability_error']
            hf_reproduced+=abs(row['comparisons']['native_vs_hf_bf16']['project_warp']['total_variation']-g['original_hf_metrics']['total_variation'])<=1e-6
            below+=row['comparisons']['native_vs_hf_bf16']['temperature_only']['total_variation']<.02
        if g['control']:
            ref=hf[key+'_hf_fp32_eager_c64_raw'];pref=hf[key+'_hf_fp32_eager_c64_p']
            for variant,storage in [('native_async',native),('native_clean_b1',native),('hf_bf16_sdpa_c64',hf),('hf_bf16_sdpa_c1',hf),('hf_bf16_eager_c64',hf)]:
                row['comparisons'][variant+'_vs_fp32']=raw_comparison(storage[key+'_'+variant+'_raw'],ref,storage[key+'_'+variant+'_p'],pref)
            for variant in ('hf_bf16_sdpa_c1','hf_bf16_eager_c64'):
                row['comparisons'][variant+'_vs_hf_c64']=raw_comparison(hf[key+'_'+variant+'_raw'],b,hf[key+'_'+variant+'_p'],pb)
            row['comparisons']['native_clean_vs_async']=raw_comparison(native[key+'_native_clean_b1_raw'],a,native[key+'_native_clean_b1_p'],pa)
            row['cutoffs']=dict(native=cutoff_info(a,pa),hf=cutoff_info(b,pb),fp32=cutoff_info(ref,pref))
        comparisons.append(row)
    result=dict(status='DIAGNOSTIC_ONLY',fingerprint=plan['fingerprint'],failed_rows=plan['full_arm_failed_rows'],reproduced_failed_rows=reproduced,
        hf_failed_rows_reproduced=hf_reproduced,temperature_only_TV_below_02=below,temperature_only_fraction=below/plan['full_arm_failed_rows'],
        amplification_fraction_interpretable=reproduced==hf_reproduced==plan['full_arm_failed_rows'],rows=comparisons,
        scope=plan['scope'],hf_gate='FAIL retained; thresholds unchanged')
    atomic_json(out/'result.json',result);(out/'DONE').write_text('Raw diagnostic complete; no operational gate changed.\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--dry-run',action='store_true');a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);plan=make_plan(a.run.resolve())
    path=out/'plan.json'
    if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Changed raw diagnostic plan; fresh output required')
    atomic_json(path,plan)
    if a.dry_run:print(json.dumps(dict(status='dry_run',goals=len(plan['goals']),failed_rows=plan['full_arm_failed_rows'],controls=sum(g['control'] for g in plan['goals']),fingerprint=plan['fingerprint'])));return
    assert_compute_node()
    for mode in ('native','hf'):
        target=out/mode;target.mkdir(exist_ok=True)
        if (target/'result.json').exists():continue
        env=build_environment(PROJECT,PROJECT/'build_cache/sparsespec/native') if mode=='native' else os.environ.copy()
        if mode=='native':env['PYTHONPATH']=os.pathsep.join([plan['native_plan']['config']['overlay_path'],str(PROJECT/'code'),env['PYTHONPATH']])
        env.update(LOCAL_RANK='0',LOCAL_WORLD_SIZE='1',PYTHONOPTIMIZE='0',VLLM_MARLIN_USE_ATOMIC_ADD='0',CUDA_LAUNCH_BLOCKING='0')
        python=PROJECT/('code/envs/sparsespec/.venv/bin/python' if mode=='native' else 'code/envs/hf/.venv/bin/python')
        with (target/'worker.log').open('a') as log:
            subprocess.run([str(python),str(PROJECT/'code/scripts/diagnose_real_target_worker.py'),'--plan',str(path),'--mode',mode,'--out',str(target)],
                env=env,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1200)
    summarize(plan,out)


if __name__=='__main__':main()
