"""Approved immutable-selection and fixed-prefix teacher controls; diagnostic only."""
from __future__ import annotations
import argparse,json,os,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.real_workload import fp
from qspec.sparsespec_build import assert_compute_node,build_environment,source_revisions
from qspec.w4_overlay import digest


def make_plan(probe):
    sources=['scripts/diagnose_sparse_variability.py','scripts/sparse_variability_worker.py',
        'qspec/prefix_controls.py','qspec/selection_repeat.py','qspec/spec.py','qspec/target_gap.py']
    result=dict(probe=probe,source_revisions=source_revisions(PROJECT/'code/third_party'),
        source_hashes={n:digest(PROJECT/'code'/n) for n in sources},input_hashes={},
        scope='DIAGNOSTIC_ONLY; no performance, changed sampler/selection/barrier, parity waiver, preservation gate or threshold adoption')
    if probe=='selection':
        files=['third_party/SparseSpec/serve/attention/backend.py','third_party/SparseSpec/serve/attention/csrc/batch_topk.cuh',
            'third_party/SparseSpec/3rdparty/raft/cpp/include/raft/matrix/detail/select_radix.cuh']
        result['source_hashes'].update({n:digest(PROJECT/'code'/n) for n in files})
        result.update(repeats=64,layers=28,kv_heads=8,score_extent=524288,selected_extent=6144,
            lengths=[34,44,51,72,99,169,219,248],cases=['distinct','cutoff_ties','all_equal','copy_all'])
    else:
        from qspec_archive.prefix_controls import specs
        names=['aligned_real_1p7b_smoke_p29_fix1','aligned_real_1p7b_smoke_p29_fix2']
        roots={n:PROJECT/'results/P2'/n for n in names};records={n:[json.loads(l) for l in (root/'b8_bf16_sparse/records.jsonl').read_text().splitlines() if l] for n,root in roots.items()}
        scene_path=PROJECT/'coord/reviews/P2_sparse_shared_prefix_scenes_codex.json';scenes=json.loads(scene_path.read_text())
        native_plan=json.loads((roots[names[1]]/'plan.json').read_text());result['native_plan']=native_plan
        result['controls']=specs(records,scenes);result['source_records']=records
        paths=[scene_path,*[root/'plan.json' for root in roots.values()],
            *[root/'b8_bf16_sparse'/name for root in roots.values() for name in ('result.json','records.jsonl','rounds.jsonl','iterations.jsonl')]]
        for rr in records.values():
            for r in rr:
                if r['entry']['observation_id'] in ('882343a66f48548ad3f6','6b8755ba549c5b85b07a'):paths.append(Path(r['target_support_file']))
        result['input_hashes']={str(p):digest(p) for p in paths}
    result['fingerprint']=fp(result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--probe',choices=['selection','teacher'],required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);plan=make_plan(a.probe);path=out/'plan.json'
    if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Changed control plan; use fresh output')
    atomic_json(path,plan)
    if a.dry_run:print(json.dumps(dict(status='CPU_PLAN_ONLY',probe=a.probe,fingerprint=plan['fingerprint'],controls=len(plan.get('controls',[])))));return
    if (out/'DONE').exists():print(json.dumps(dict(status='already_complete',probe=a.probe)));return
    assert_compute_node();env=build_environment(PROJECT,PROJECT/'build_cache/sparsespec/native')
    if a.probe=='teacher':env['PYTHONPATH']=os.pathsep.join([plan['native_plan']['config']['overlay_path'],str(PROJECT/'code'),env['PYTHONPATH']])
    env.update(LOCAL_RANK='0',LOCAL_WORLD_SIZE='1',PYTHONOPTIMIZE='0',VLLM_MARLIN_USE_ATOMIC_ADD='0',CUDA_LAUNCH_BLOCKING='0')
    with (out/'worker.log').open('a') as log:
        subprocess.run([str(PROJECT/'code/envs/sparsespec/.venv/bin/python'),str(PROJECT/'code/scripts/sparse_variability_worker.py'),
            '--plan',str(path),'--out',str(out)],env=env,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=2400)


if __name__=='__main__':main()
