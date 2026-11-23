"""P2.5 CPU-safe planner/resumable launcher for standalone Marlin layer gates."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.marlin_gate import TOLERANCES,sha_file,stamp,validate_headers
from qspec.checkpoint_shards import inventory
from qspec.marlin_reference_v4 import POLICY,configure,validate_layer
from qspec.native_models import SHAPE_KEYS,cached_config,model_checkpoint,model_output
from qspec.runio import manifest_revision
from qspec.sparsespec_build import assert_compute_node,build_environment
from qspec.sparsespec_check import fingerprint


def make_plan(a,out):
    root=a.checkpoint.resolve()
    cfg=json.loads((root/'packed/config.json').read_text())
    model=getattr(a,'model','Qwen/Qwen3-1.7B');revision=manifest_revision(model)
    target=cached_config(PROJECT,model,revision)
    if any(cfg[key]!=target[key] for key in SHAPE_KEYS):raise ValueError('Checkpoint geometry differs from selected model')
    quant_prov=json.loads((root/'config_qspec.json').read_text())
    if quant_prov.get('model')!=model or quant_prov.get('model_revision','unknown') not in ('unknown',revision):
        raise ValueError('Checkpoint model/revision differs from selected model')
    dense_dir=root/'dense_bf16'
    if not (dense_dir/'DONE').is_file():
        raise ValueError('Completed dense_bf16 export required; run scripts/densify.py first. dense/ may still contain packed integer weights.')
    dense_cfg=json.loads((dense_dir/'config.json').read_text())
    densify=json.loads((dense_dir/'densify_report.json').read_text())
    if dense_cfg.get('quantization_config') or any(dense_cfg[key]!=target[key] for key in SHAPE_KEYS):
        raise ValueError('dense_bf16 config is quantized or differs from selected model')
    if (densify.get('bits'),densify.get('group'),densify.get('layers_checked'))!=(4,128,cfg['num_hidden_layers']*7) or not 1<=densify.get('max_distinct',0)<=16 or not all(densify.get(key) is True for key in ('ok','embed_unchanged','lm_head_unchanged')):
        raise ValueError('dense_bf16 export validation is incomplete or failed')
    packed,packed_headers=inventory(root/'packed')
    dense,dense_headers=inventory(dense_dir)
    layout=validate_headers(cfg,packed_headers,dense_headers)
    layers=list(range(cfg['num_hidden_layers'])) if a.layers=='all' else sorted(set(map(int,a.layers.split(','))))
    if not layers or min(layers)<0 or max(layers)>=cfg['num_hidden_layers']:raise ValueError('Invalid requested layers')
    rows=list(map(int,a.rows.split(',')))
    if not rows or len(set(rows))!=len(rows) or min(rows)<1 or max(rows)>640:raise ValueError('Invalid row counts')
    if not 2<=a.repeats<=100 or not 10<=a.samples<=100:raise ValueError('Require repeats2..100 and samples10..100')
    site=PROJECT/'code/envs/sparsespec/.venv/lib/python3.12/site-packages'
    selected=['vllm/_C.abi3.so','vllm/_custom_ops.py','vllm/scalar_type.py',
              'vllm/model_executor/parameter.py',
              'vllm/model_executor/layers/quantization/kernels/mixed_precision/marlin.py',
              'vllm/model_executor/layers/quantization/kernels/mixed_precision/MPLinearKernel.py',
              'vllm/model_executor/layers/quantization/utils/marlin_utils.py',
              'vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py',
              'compressed_tensors/compressors/quantized_compressors/pack_quantized.py']
    paths=[*[Path(p) for p in packed['files']+dense['files']],root/'packed/config.json',root/'config_qspec.json',
           dense_dir/'config.json',dense_dir/'densify_report.json',dense_dir/'DONE',*[site/p for p in selected]]
    cache_path=out/'file_fingerprints.json';cache=json.loads(cache_path.read_text()) if cache_path.exists() else {}
    artifacts={}
    for path in paths:
        key=str(path);current=stamp(path);old=cache.get(key)
        info=old if old and old['stamp']==current else dict(stamp=current,sha256=sha_file(path))
        artifacts[key]=info
        cache[key]=info;atomic_json(cache_path,cache)
    own=['scripts/check_marlin_draft_v4.py','scripts/marlin_gate_worker_v4.py','qspec/marlin_gate.py',
         'qspec/checkpoint_shards.py','qspec/native_models.py','qspec/runio.py','qspec/marlin_reference_v4.py',
         'qspec/generation.py','qspec/sparsespec_build.py','qspec/sparsespec_check.py']
    config=dict(model=model,target_model_revision=revision,checkpoint=str(root),packed_checkpoint=packed,dense_checkpoint=dense,layout=layout,layers=layers,
                total_model_layers=cfg['num_hidden_layers'],rows=rows,repeats=a.repeats,samples=a.samples,warmup=20,
                seed=20261123,eviction_bytes=128*1024*1024,tolerances=TOLERANCES,
                source_quantization=quant_prov,source_model_revision=quant_prov.get('model_revision','unknown'),
                artifacts=artifacts,abi='Installed vLLM0.12 Marlin in SparseSpec env, BF16/uint4b8/group128/TP1; no vendored GPU kernel',
                reference='Existing dense_bf16 reconstructed W4 weights, NOT unquantized BF16 target weights',
                parameter_shim='TP1 rank/world metadata patched only during official reference parameter construction; no engine/distributed initialization')
    plan=dict(config=config,source_hashes={name:fingerprint((PROJECT/'code'/name).read_text()) for name in own},
              scope='Standalone per-layer projection gate and cache-sensitive microbench; not native integration, end-to-end speedup or model exactness')
    configure(plan,PROJECT)
    plan['fingerprint']=fingerprint(plan);return plan


def report(out,plan):
    results=[]
    for layer in plan['config']['layers']:
        p=out/f'layer_{layer:03}'/'result.json'
        if p.exists():
            r=json.loads(p.read_text())
            if r['fingerprint']!=plan['fingerprint'] or r['configuration']!=plan['config'] or r['layer']!=layer or r['gate']!='PASS':
                raise ValueError('Incompatible/non-PASS saved gate')
            validate_layer(r,plan['config'])
            artifact=Path(r['artifact']['path'])
            if not artifact.exists() or sha_file(artifact)!=r['artifact']['sha256']:raise ValueError('Changed/incomplete repacked layer artifact')
            results.append(r)
    complete=len(results)==len(plan['config']['layers'])
    summary=dict(status='PASS' if complete else 'pending',completed_layers=[r['layer'] for r in results],
                 expected_layers=plan['config']['layers'],full_model_artifact=complete and len(results)==plan['config']['total_model_layers'],
                 fingerprint=plan['fingerprint'],tolerances=plan['config']['tolerances'],scope=plan['scope'])
    summary.update(proof_version=4,reference_policy=POLICY,retained_legacy_failures=plan['config'].get('retained_legacy_failures',{}))
    atomic_json(out/'summary.json',summary)
    artifact_manifest=dict(layout='vllm0.12.Marlin.W4A16.uint4b8.g128.TP1',plan_fingerprint=plan['fingerprint'],
                           full_model_artifact=summary['full_model_artifact'],source_model_revision=plan['config']['source_model_revision'],
                           layers={str(r['layer']):r['artifact'] for r in results},fusion_layout=plan['config']['layout'])
    artifact_manifest.update(proof_version=4,reference_policy=POLICY)
    atomic_json(out/'marlin_manifest.json',artifact_manifest)
    lines=['# P2.5 v4 FP32-reference Marlin gate','',f'{summary["status"]}: {len(results)}/{len(plan["config"]["layers"])} requested layers.',
           '',plan['scope'],'','BF16 baseline uses reconstructed W4 weights. Original quantizer revision is recorded as supplied; unknown stays unknown.','',
           '| Layer | Projection | Rows | Eager warm BF16/W4 | Graph warm BF16/W4 | Graph L2-pressure BF16/W4 |','|---|---|---|---|---|---|']
    for r in results:
        for t in r['timings']:
            ratios=[t['modes'][mode]['bf16_over_w4'] for mode in ('eager_warm','graph_warm','graph_l2_pressure')]
            lines.append(f'| {r["layer"]} | {t["projection"]} | {t["rows"]} | {ratios[0]:.3f} | {ratios[1]:.3f} | {ratios[2]:.3f} |')
    lines+=['','Ratios >1 mean W4 GEMMs faster. No minimum speedup is a correctness gate.',
            'Warm repeated kernels can keep weights in L2. Pressure samples touch128MiB before a one-call graph, outside the timed event.',
            'The four-projection sequence uses independent fixed inputs in native order; no attention/norm/nonlinearity/head/cache/scheduler costs.',
            'Do not sum isolated medians and call them a measured block or model latency. No model distribution/cache gate is supplied.','']
    lines += ['', 'Authoritative reference: TF32-off FP32 GEMM of exact reconstructed BF16 weights, then rounded to BF16.',
              'Legacy default-BF16 comparisons are retained as non-gating diagnostics; timing still uses native/default BF16.',
              'Legacy 1.7B proofs remain unchanged. This v4 proof requires version-aware validation before integration.',
              'Retained failed legacy cases:', *[f'- {path}' for path in plan['config'].get('retained_legacy_failures',{})], '']
    (out/'summary.md').write_text('\n'.join(lines));return summary


def terminate(proc):
    if proc.poll() is not None:return
    os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=5)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='Qwen/Qwen3-8B');p.add_argument('--checkpoint',type=Path)
    p.add_argument('--layers',default='all');p.add_argument('--rows',default='8,16,32')
    p.add_argument('--repeats',type=int,default=20);p.add_argument('--samples',type=int,default=20)
    p.add_argument('--max-seconds',type=int,default=2700);p.add_argument('--dry-run',action='store_true')
    p.add_argument('--out',type=Path);a=p.parse_args()
    a.checkpoint=a.checkpoint or model_checkpoint(PROJECT,a.model)
    a.out=a.out or model_output(PROJECT,'marlin_gate_v4',a.model)
    if not 300<=a.max_seconds<=2800:p.error('max-seconds300..2800')
    started=time.monotonic();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.marlin.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);plan=make_plan(a,out);path=out/'plan.json'
        if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Changed config/source: use fresh output')
        atomic_json(path,plan);state=report(out,plan)
        if a.dry_run:print(json.dumps(dict(status='dry_run',layers=len(plan['config']['layers']),rows=plan['config']['rows'],fingerprint=plan['fingerprint'])));return
        assert_compute_node();env=build_environment(PROJECT,PROJECT/'build_cache/sparsespec/native')
        env.update(LOCAL_RANK='0',LOCAL_WORLD_SIZE='1',PYTHONOPTIMIZE='0')
        env.pop('VLLM_MARLIN_INPUT_DTYPE',None);env['VLLM_MARLIN_USE_ATOMIC_ADD']='0'
        def interrupt(*ignored):raise KeyboardInterrupt()
        signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
        for layer in plan['config']['layers']:
            target=out/f'layer_{layer:03}';target.mkdir(exist_ok=True)
            if (target/'result.json').exists():continue
            remaining=a.max_seconds-(time.monotonic()-started)-15
            if remaining<300:atomic_json(out/'PAUSED.json',dict(next_layer=layer,reason='keep five-minute setup window'));return
            with (target/'worker.log').open('a') as log:
                proc=subprocess.Popen([str(PROJECT/'code/envs/sparsespec/.venv/bin/python'),str(PROJECT/'code/scripts/marlin_gate_worker_v4.py'),
                    '--plan',str(path),'--layer',str(layer),'--out',str(target)],env=env,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:code=proc.wait(timeout=remaining)
                except (subprocess.TimeoutExpired,KeyboardInterrupt):
                    terminate(proc);atomic_json(out/'PAUSED.json',dict(next_layer=layer,reason='timeout/turnover'));return
                except BaseException:terminate(proc);raise
            if code:
                atomic_json(out/'FAILED.json',dict(layer=layer,returncode=code,log=str(target/'worker.log')))
                raise RuntimeError('Marlin ABI/reference gate failed; preserve log, do not loosen tolerances')
            state=report(out,plan)
        if state['status']=='PASS':(out/'DONE').write_text('Requested layer gates complete; inspect full_model_artifact before reuse.\n')
        (out/'PAUSED.json').unlink(missing_ok=True);(out/'FAILED.json').unlink(missing_ok=True)
        print(json.dumps(state))


if __name__=='__main__':main()
