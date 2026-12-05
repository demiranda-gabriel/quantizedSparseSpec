"""P6 queue: submit whole cohorts (contemporaneous base inside each) under the 16-job ceiling.

Python 3.6 compatible (login node). Usage: q.py tick | q.py loop | q.py status
A cohort is submitted only as a unit. Sparse runs get a companion validation job once DONE.
"""
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
P5 = PROJECT / 'results/P5_astra'
MATH = 'results/P2/real_workload_8b/workload.json'
MANIFEST = 'results/P2/marlin_gate_8b_fp32_v4/marlin_manifest.json'
LIMIT = 16
PREFIX = 'tinyml:astra_p6_'
HQ = [os.path.expanduser('~/.local/bin/hq')]


def gate(k):
    if k == 4:
        return P5 / 'native_gate_8b/capacity_kernel_gate/result.json'
    return ROOT / ('native_8b_k%d' % k) / 'capacity_kernel_gate/result.json'


def real(name, code, arm, k, batch, cap, workload=MATH, manifest=MANIFEST, profile=False, extra=()):
    args = [code + '/scripts/run_isolated_jit.py', '--', code + '/scripts/benchmark_real_8b.py', '--model', 'Qwen/Qwen3-8B',
            '--workload', workload, '--manifest', manifest, '--native-gate', gate(k), '--batches', batch, '--k', k, '--arms', arm,
            '--diagnostic-cap', cap, '--budget-ratio', '.2', '--mem-fraction', '.85', '--reserve-gib', '5', '--arm-seconds', '2300',
            '--max-seconds', '2800', '--stage-rows', '--parallel-cdf', '--fold-stall',
            '--profile-components' if profile else '--timing-only', *extra, '--out', ROOT / name]
    return dict(name=name, args=[str(a) for a in args], done=str(ROOT / name / 'DONE'), arm=arm, batch=batch, code=code)


def cohort(prefix, rep, settings, batch, cap, code='code_astra_closeout', **kw):
    """settings: list of (label, arm, k). Repeat 2 reverses submission order."""
    jobs = [real('%s_r%d_%s' % (prefix, rep, label), code, arm, k, batch, cap, **kw) for label, arm, k in settings]
    return jobs if rep % 2 else jobs[::-1]


def spec(ks):
    return [('base', 'bf16_full', 4)] + [(a + str(k), arm, k) for k in ks for a, arm in (('full', 'w4_full'), ('s20', 'w4_sparse'))]


def cohorts():
    """Ordered list of (cohort name, [jobs]). Extended by queue.d/*.json written later (same job dict schema)."""
    out = []
    for rep in (1, 2):
        out.append(('b16_c2048_k4_r%d' % rep, cohort('e1_math_b16_c2048', rep, spec([4]), 16, 2048)))
    for rep in (1, 2):
        out.append(('k6rec_b16_c2048_r%d' % rep, cohort('e1_math_b16_c2048_k6', rep, spec([6]), 16, 2048)))
    out.append(('pilot', [real('e1_pilot_b16_c2048_r1_base', 'code_astra_closeout', 'bf16_full', 4, 16, 2048, workload='results/P6_astra/pilot.json')]))
    for rep in (1, 2):
        out.append(('b32_c1024_k23_r%d' % rep, cohort('e1_math_b32_c1024', rep, spec([2, 3]), 32, 1024)))
    extra = ROOT / 'queue.d'
    if extra.is_dir():
        for path in sorted(extra.glob('*.json')):
            for name, jobs in json.loads(path.read_text()):
                out.append((name, jobs))
    return out


def listing():
    jobs = {}
    for client in (['hqb'], HQ):
        try:
            raw = subprocess.check_output(client + ['--output-mode', 'json', 'job', 'list'], cwd=str(PROJECT), universal_newlines=True, stderr=subprocess.DEVNULL)
            for j in json.loads(raw):
                if j['name'].startswith(PREFIX) and (j['task_stats']['running'] or j['task_stats']['waiting']):
                    jobs[j['name'][len('tinyml:astra_p6_'):]] = j['id']
        except Exception as exc:  # the shared server is optional
            if client == ['hqb']:
                raise
    return jobs


def submit(job):
    msg = subprocess.check_output(['code/scripts/hqsub.sh', 'astra_p6_' + job['name'], 'hf', '3', '--'] + job['args'], cwd=str(PROJECT), universal_newlines=True)
    return int(re.search(r'job ID: (\d+)', msg).group(1))


def validation(job):
    v = ROOT / 'validation' / job['name']
    code = job['code']
    return dict(name='val_' + job['name'], done=str(v / 'TRACE_COMPLETE'), arm='validation', code=code,
                args=[code + '/scripts/run_isolated_jit.py', '--', code + '/scripts/trace_sparse_replay.py', '--source', str(ROOT / job['name']),
                      '--out', str(v), '--rounds', '16', '--start-round', '32', '--held-state'])


def ready(job):
    """Optional precondition: {'requires': [path relative to ROOT, key, value]} on a JSON file."""
    need = job.get('requires')
    if not need:
        return True
    path = ROOT / need[0]
    return path.is_file() and json.loads(path.read_text()).get(need[1]) == need[2]


def tick():
    path = ROOT / 'receipts.json'
    with (ROOT / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipts = json.loads(path.read_text())
        active = listing()
        budget = LIMIT - len(active)
        plan = cohorts()
        # Companion validation for finished sparse timing runs.
        vals = []
        for name, jobs in list(plan):
            for job in jobs:
                if job['arm'] == 'w4_sparse' and '--timing-only' in job['args'] and Path(job['done']).exists():
                    vals.append(('val_' + job['name'], [validation(job)]))
        plan = vals + plan
        for name, jobs in plan:
            pending = [j for j in jobs if j['name'] not in receipts]
            if not pending:
                continue
            if any(not ready(j) for j in pending):
                continue
            if len(pending) > budget:
                if not name.startswith('val_'):
                    break  # keep cohort order; validations may be skipped over
                continue
            for job in pending:
                receipts[job['name']] = submit(job)
                budget -= 1
                tmp = path.with_suffix('.tmp')
                tmp.write_text(json.dumps(receipts, indent=2) + '\n')
                tmp.replace(path)
                print(time.strftime('%H:%M:%S'), 'submitted', job['name'], receipts[job['name']], flush=True)
    return active


def status():
    receipts = json.loads((ROOT / 'receipts.json').read_text())
    active = listing()
    plan = cohorts()
    for name, jobs in plan:
        for job in jobs:
            state = 'DONE' if Path(job['done']).exists() else ('active' if job['name'] in active else ('submitted?' if job['name'] in receipts else 'queued'))
            if (ROOT / job['name'] / 'FAILED.json').exists():
                state = 'FAILED'
            print('%-22s %-44s %-10s %s' % (name, job['name'], state, receipts.get(job['name'], '')))


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'status'
    if mode == 'tick':
        tick()
    elif mode == 'status':
        status()
    elif mode == 'loop':
        while not (ROOT / 'STOP_QUEUE').exists():
            try:
                tick()
            except Exception as exc:
                print('tick error', repr(exc), flush=True)
            time.sleep(120)
