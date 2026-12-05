"""One additional full-mode batch-size control for an existing greedy diagnostic goal."""
from __future__ import annotations
import argparse,copy,json,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.sparsespec_check import fingerprint,validate_gate
from qspec.sparsespec_build import assert_compute_node,build_environment


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--parent',type=Path,default=PROJECT/'results/D/greedy_diagnosis')
 p.add_argument('--problem-id',default='math500:test/algebra/2430.json')
 p.add_argument('--out',type=Path,default=PROJECT/'results/D/greedy_2430_control')
 p.add_argument('--dry-run',action='store_true');a=p.parse_args()
 parent=json.loads((a.parent/'plan.json').read_text());pid=a.problem_id;g=parent['goals'][pid]
 original=next(u for u in parent['units'] if u['kind']=='full_original' and pid in u['goals'])
 u=copy.deepcopy(original['native_unit']);u['inputs']=[i for i in u['inputs'] if i['problem_id']==pid]
 unit=dict(name='full_single_extra',kind='full_single',native_unit=u,
           goals={pid:dict(g,expected_token=g['full_token'])},force_full_reference=True)
 hashes=dict(parent['source_hashes'])
 hashes['scripts/probe_native_greedy_control.py']=fingerprint(Path(__file__).read_text())
 plan=dict(original_plan=parent['original_plan'],original_plan_fingerprint=parent['original_plan_fingerprint'],
           goals={pid:g},units=[unit],source_hashes=hashes,parent_fingerprint=parent['fingerprint'],
           scope='Posthoc outlier batch-composition calibration only; no correctness waiver')
 plan['fingerprint']=fingerprint(plan);out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);path=out/'plan.json'
 if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Changed control/source: fresh out required')
 atomic_json(path,plan)
 if a.dry_run:print(json.dumps(dict(status='dry_run',problem_id=pid,index=g['index'],out=str(out))));return
 assert_compute_node();validate_gate(PROJECT/'results/D/sm80')
 target=out/unit['name'];result=target/'result.json'
 if result.exists():
  r=json.loads(result.read_text())
  if r['fingerprint']!=plan['fingerprint'] or not r['complete']:raise ValueError('Incompatible/incomplete existing control')
  print(json.dumps(dict(status='complete',result=str(result))));return
 env=build_environment(PROJECT,PROJECT/'build_cache/sparsespec/native');env.update(LOCAL_RANK='0',LOCAL_WORLD_SIZE='1')
 python=PROJECT/'code/envs/sparsespec/.venv/bin/python'
 os.chdir(PROJECT/'code/third_party/SparseSpec')
 os.execve(python,[str(python),str(PROJECT/'code/scripts/diagnose_native_greedy_worker.py'),
    '--plan',str(path),'--unit',unit['name'],'--out',str(target)],env)
if __name__=='__main__':main()
