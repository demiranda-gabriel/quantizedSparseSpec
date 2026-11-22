"""D2 resumable native SparseSpec-vs-native-dense experiment controller (CPU-safe dry run)."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qspec.data import format_prompt, load_tokenizer, load_benchmark, math_development_split, read_manifest
from qspec.generation import PROJECT, atomic_json, select_problems
from qspec.sparsespec_build import assert_compute_node, build_environment, source_revisions
from qspec.sparsespec_check import MODEL, acceptance, compare_tokens, fingerprint, summarize_records, validate_gate


def report(out, plan):
    records, rounds, timings = [], [], []
    complete = []
    for unit in plan['units']:
        path = out / unit['name'] / 'result.json'
        if not path.is_file():
            continue
        result = json.loads(path.read_text())
        if result['fingerprint'] != plan['fingerprint'] or result['unit'] != unit:
            raise ValueError(f'Incompatible saved unit {path}')
        complete.append(unit['name'])
        records.extend(result['records']); rounds.extend(result['rounds']); timings.append(result['timing'])
    summary = dict(status='complete' if len(complete) == len(plan['units']) else 'pending',
                   completed_units=complete, expected_units=len(plan['units']),
                   configuration=plan['config'], greedy_parity=None, sampled={}, acceptance={}, throughput={})
    greedy_units = [u for u in plan['units'] if u['suite'] == 'greedy']
    if all(u['name'] in complete for u in greedy_units):
        outputs = {mode: {r['problem_id']: r['raw_output_token_ids'] for r in records
                          if r['suite'] == 'greedy' and r['mode'] == mode} for mode in ('full', 'pillar')}
        summary['greedy_parity'] = compare_tokens(outputs['full'], outputs['pillar'], plan['config']['eos_ids'])
    for mode in ('full','pillar'):
        sample = [r for r in records if r['suite'] == 'sampled' and r['mode'] == mode]
        summary['sampled'][mode] = summarize_records(sample)
        rs = [r for r in rounds if r['suite'] == 'sampled' and r['mode'] == mode]
        summary['acceptance'][mode] = acceptance(rs, plan['config']['k'])
        ts = [t for t in timings if t['suite'] == 'sampled' and t['mode'] == mode]
        seconds = sum(t['engine_seconds'] for t in ts)
        summary['throughput'][mode] = dict(completed_chunks=len(ts),
            configured_batch=plan['config']['batch'], peak_observed_active=max([t['peak_active'] for t in ts], default=0),
            output_tokens=sum(r['total_tokens'] for r in sample), engine_seconds=seconds,
            output_tokens_per_second=sum(r['total_tokens'] for r in sample)/seconds if seconds else None,
            scope='synchronized wall time, prefill+decode+scheduler+warping+instrumentation; excludes model init and 32-token warmup',
            comparability='sampled trajectories differ; workload throughput, not fixed-work kernel speedup')
    atomic_json(out/'summary.json', summary)
    atomic_json(out/'acceptance.json', [r for r in rounds if r['suite'] == 'sampled'])
    if summary['status'] == 'complete':
        (out/'DONE').write_text('All units complete; inspect summary.json greedy_parity for PASS/FAIL.\n')
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=PROJECT/'results/D/checks')
    ap.add_argument('--d1', type=Path, default=PROJECT/'results/D/sm80')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--suite', choices=['all','greedy','sampled'], default='all')
    ap.add_argument('--max-new-tokens', type=int, default=16384)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--budget', type=float, default=.05)
    ap.add_argument('--seed', type=int, default=20261122)
    ap.add_argument('--max-seconds', type=int, default=2700)
    ap.add_argument('--unit', help='Run one named chunk, preserving the complete plan')
    args = ap.parse_args()
    if args.batch < 8 or args.max_new_tokens < 1 or args.k < 1 or not 0 < args.budget <= 1:
        ap.error('batch>=8, cap>0, k>0, 0<budget<=1 required')
    if not 60 <= args.max_seconds <= 2800:
        ap.error('max-seconds must be 60..2800 to stay within the 50-minute job window')
    started = time.monotonic()
    manifest = read_manifest(PROJECT/'hf_cache')
    revision = manifest['models'][MODEL]['revision']
    # Native loader defaults to main. Verify that offline main resolves to the pinned checkpoint.
    cache = PROJECT/'hf_cache/hub'/('models--'+MODEL.replace('/','--'))
    if (cache/'refs/main').read_text().strip() != revision:
        raise ValueError('Native offline main is not the pinned manifest revision')
    tokenizer = load_tokenizer(MODEL)
    eos = sorted({int(x) for x in [tokenizer.eos_token_id,
                    tokenizer.convert_tokens_to_ids('<|endoftext|>'),
                    tokenizer.convert_tokens_to_ids('<|im_end|>')] if x is not None})
    config = dict(model_id=MODEL, model_revision=revision, source_revisions=source_revisions(PROJECT/'code/third_party'),
                  code_commit=subprocess.check_output(['git','-C',str(PROJECT/'code'),'rev-parse','HEAD'],text=True).strip(),
                  batch=args.batch, k=args.k, budget=args.budget, min_budget=128, cap=args.max_new_tokens,
                  seed=args.seed, temperature=.6, top_p=.95, top_k=20, eos_ids=eos,
                  sampler='qspec.spec.warp_probs + exponential race; both native modes, TP=1',
                  seed_scope='per unit, not per request; batch and ordering are immutable',
                  cuda_graph=False, warmup_tokens=32)
    relevant = ['scripts/check_sparsespec.py', 'scripts/sparsespec_check_worker.py',
                'qspec/sparsespec_check.py', 'qspec/sparsespec_build.py', 'qspec/data.py',
                'qspec/generation.py', 'qspec/grade.py', 'qspec/spec.py']
    config['source_hashes'] = {name: fingerprint((PROJECT/'code'/name).read_text()) for name in relevant}
    # Unrelated shared-repository commits must not invalidate completed chunks.
    # Keep their original recorded commit if every relevant file is identical.
    saved_plan = args.out.resolve()/'plan.json'
    if saved_plan.is_file():
        old = json.loads(saved_plan.read_text())['config']
        if old.get('source_hashes') == config['source_hashes']:
            config['code_commit'] = old['code_commit']
    dev, _ = math_development_split(load_benchmark('math500'))
    selections = dict(greedy=dev[:20], sampled=select_problems('pilot',seed=args.seed))
    units = []
    for suite, problems in selections.items():
        inputs = [dict(problem_id=p.problem_id, dataset=p.meta['dataset'], gold=p.gold_answer,
                       prompt_token_ids=list(format_prompt(p,tokenizer,tokenize=True))) for p in problems]
        for mode in ('full','pillar'):
            for offset in range(0,len(inputs),args.batch):
                units.append(dict(name=f'{suite}_{mode}_{offset//args.batch:02d}', suite=suite, mode=mode,
                                  inputs=inputs[offset:offset+args.batch], seed=args.seed+offset))
    plan = dict(config=config, units=units)
    plan['fingerprint'] = fingerprint(plan)
    args.out = args.out.resolve(); args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'.controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        existing = args.out/'plan.json'
        if existing.is_file() and json.loads(existing.read_text()) != plan:
            raise ValueError('Changed code/settings/inputs: use a new --out directory')
        atomic_json(existing, plan)
        summary = report(args.out,plan)
        if args.dry_run:
            print(json.dumps(dict(status='dry-run', units=len(units), d1_passed=(args.d1/'DONE').is_file(),
                                  fingerprint=plan['fingerprint'], out=str(args.out)), indent=2)); return
        assert_compute_node(); validate_gate(args.d1)
        env = build_environment(PROJECT, PROJECT/'build_cache/sparsespec/native')
        env.update(HF_HUB_OFFLINE='1', LOCAL_RANK='0', LOCAL_WORLD_SIZE='1')
        python = PROJECT/'code/envs/sparsespec/.venv/bin/python'
        for unit in units:
            if args.unit and unit['name'] != args.unit: continue
            if args.suite != 'all' and unit['suite'] != args.suite: continue
            target = args.out/unit['name']; target.mkdir(exist_ok=True)
            if (target/'result.json').is_file(): continue
            remaining = args.max_seconds-(time.monotonic()-started)-15
            if remaining <= 30:
                atomic_json(args.out/'PAUSED.json',dict(reason='job time budget', next_unit=unit['name'])); return
            command = [str(python),str(PROJECT/'code/scripts/sparsespec_check_worker.py'),
                       '--plan',str(existing),'--unit',unit['name'],'--out',str(target)]
            with (target/'worker.log').open('a') as log:
                process = subprocess.Popen(command,env=env,cwd=PROJECT/'code/third_party/SparseSpec',
                                           stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    code = process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGTERM)
                    try: process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid,signal.SIGKILL); process.wait()
                    atomic_json(args.out/'PAUSED.json',dict(reason='unfinished chunk timed out; rerun command', next_unit=unit['name']))
                    report(args.out,plan); return
            if code:
                atomic_json(args.out/'FAILED.json',dict(unit=unit['name'], returncode=code,log=str(target/'worker.log')))
                raise RuntimeError(f"Worker failed: {target/'worker.log'}")
            summary = report(args.out,plan)
        if args.unit and args.unit not in {u['name'] for u in units}: ap.error('Unknown --unit')
        (args.out/'FAILED.json').unlink(missing_ok=True)
        (args.out/'PAUSED.json').unlink(missing_ok=True)
        print(json.dumps(summary,indent=2))

if __name__ == '__main__': main()
