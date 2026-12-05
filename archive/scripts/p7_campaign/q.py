"""P7 queue: submit whole cohorts (contemporaneous base inside each) under the 10-GPU-job ceiling.

Copy next to the results (results/P7_perf/) and run from the project directory:
  q.py gen-t1 CODE | gen-profile CODE | gen-t2 BEFORE AFTER | tick | loop | status
A cohort is submitted only as a unit. Sparse timing runs get a companion validation job once DONE.
"""
import fcntl
import json
import re
import subprocess
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
REL = ROOT.relative_to(PROJECT)
MATH = 'results/P2/real_workload_8b/workload.json'
MANIFEST = {24: 'results/P6_astra/marlin_b24/marlin_manifest.json'}
DEFAULT_MANIFEST = 'results/P2/marlin_gate_8b_fp32_v4/marlin_manifest.json'
# The P5 k4 proof pins an older producer hash of scripts/benchmark_native_scaling.py; P7 uses a fresh k4 proof from its own checkout.
GATE = {4: str(REL / 'native_8b_k4/capacity_kernel_gate/result.json'),
        6: 'results/P6_astra/native_8b_k6/capacity_kernel_gate/result.json'}
LIMIT = 10
PREFIX = 'tinyml:p7_'
ARMS = dict(base=('bf16_full', 4), full4=('w4_full', 4), full6=('w4_full', 6), s204=('w4_sparse', 4), s206=('w4_sparse', 6))


def real(name, code, label, batch, cap, profile=False, fair=True, validate=True):
    arm, k = ARMS[label]
    args = [code + '/scripts/run_isolated_jit.py', '--', code + '/scripts/benchmark_real_8b.py', '--model', 'Qwen/Qwen3-8B',
            '--workload', MATH, '--manifest', MANIFEST.get(batch, DEFAULT_MANIFEST), '--native-gate', GATE[k], '--batches', batch, '--k', k,
            '--arms', arm, '--diagnostic-cap', cap, '--budget-ratio', '.2', '--mem-fraction', '.85', '--reserve-gib', '5',
            '--arm-seconds', '2300', '--max-seconds', '2800', '--stage-rows', '--parallel-cdf', '--fold-stall',
            '--profile-components' if profile else '--timing-only'] + (['--refill-chunk-per-event'] if fair else []) + ['--out', str(REL / name)]
    return dict(name=name, args=[str(a) for a in args], done=str(REL / name / 'DONE'), arm=arm, batch=batch, code=code,
                kind='profile' if profile else 'timing', validate=validate)


def cohort(prefix, rep, labels, batch, cap, code, **kw):
    jobs = [real('%s_r%d_%s' % (prefix, rep, label), code, label, batch, cap, **kw) for label in labels]
    return jobs if rep % 2 else jobs[::-1]


def write(name, plan):
    (ROOT / 'queue.d').mkdir(exist_ok=True)
    (ROOT / 'queue.d' / name).write_text(json.dumps(plan, indent=1) + '\n')


def gen_t1(code):
    labels = ['base', 'full4', 'full6', 's204', 's206']
    plan = []
    # Batch 32 / cap 2,048 does not fit the matched KV pool (73,664-73,792 pages needed, 72,654 available): not queued.
    for batch, cap in ((32, 1024), (24, 1024), (16, 1024), (24, 2048), (16, 2048), (8, 4096), (16, 4096)):
        for rep in (1, 2):
            plan.append(('t1_b%d_c%d_r%d' % (batch, cap, rep), cohort('t1_b%d_c%d' % (batch, cap), rep, labels, batch, cap, code)))
    write('10_t1.json', plan)


def gen_profile(code, tag='prof'):
    plan = [('%s_b%d' % (tag, batch), [real('%s_b%d_c4096_%s' % (tag, batch, label), code, label, batch, 4096, profile=True)
                                       for label in ('base', 'full6', 's206')]) for batch in (8, 16)]
    write('20_%s.json' % tag, plan)


def gen_t2(before, after, tag='t2', cells=((8, 4096), (16, 4096), (32, 1024))):
    """Before/after engines inside one cohort (k4 arms too at cap 4,096); repeat 2 reverses the order."""
    plan = []
    for batch, cap in cells:
        labels = ['base', 'full6', 's206'] + (['full4', 's204'] if cap == 4096 else [])
        for rep in (1, 2):
            jobs = []
            for label in labels:
                for side, code in (('pre', before), ('post', after)):
                    # The pre-change engine's sparse companions are covered by Task 1; only the changed engine is re-validated here.
                    jobs.append(real('%s_b%d_c%d_r%d_%s_%s' % (tag, batch, cap, rep, side, label), code, label, batch, cap, validate=side == 'post'))
            plan.append(('%s_b%d_c%d_r%d' % (tag, batch, cap, rep), jobs if rep % 2 else jobs[::-1]))
    write('30_%s.json' % tag, plan)


def cohorts():
    out = []
    for path in sorted((ROOT / 'queue.d').glob('*.json')):
        out.extend((name, jobs) for name, jobs in json.loads(path.read_text()))
    return out


def listing():
    raw = subprocess.check_output(['hqb', '--output-mode', 'json', 'job', 'list'], cwd=str(PROJECT), universal_newlines=True, stderr=subprocess.DEVNULL)
    return {j['name'][len(PREFIX):]: j['id'] for j in json.loads(raw)
            if j['name'].startswith(PREFIX) and not j['name'].startswith(PREFIX + 'cpu_') and (j['task_stats']['running'] or j['task_stats']['waiting'])}


def submit(job):
    msg = subprocess.check_output(['code/scripts/hqsub.sh', 'p7_' + job['name'], 'hf', '3', '--'] + job['args'], cwd=str(PROJECT),
                                  universal_newlines=True, stderr=subprocess.DEVNULL)
    return int(re.search(r'job ID: (\d+)', msg).group(1))


def validation(job):
    v = REL / 'validation' / job['name']
    code = job['code']
    return dict(name='val_' + job['name'], done=str(v / 'TRACE_COMPLETE'), arm='validation', code=code, kind='validation',
                args=[code + '/scripts/run_isolated_jit.py', '--', code + '/scripts/trace_sparse_replay.py', '--source', str(REL / job['name']),
                      '--out', str(v), '--rounds', '16', '--start-round', '32', '--held-state'])


def full_plan():
    plan = cohorts()
    vals = []
    for name, jobs in plan:
        for job in jobs:
            if job['arm'] == 'w4_sparse' and job['kind'] == 'timing' and job.get('validate', True) and (PROJECT / job['done']).exists():
                vals.append(('val_' + job['name'], [validation(job)]))
    return plan + vals  # cohorts first: companions fill the slots only when no cohort is waiting


def tick():
    path = ROOT / 'receipts.json'
    with (ROOT / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipts = json.loads(path.read_text()) if path.exists() else {}
        active = listing()
        budget = LIMIT - len(active)
        open_jobs = 0
        for name, jobs in full_plan():
            open_jobs += sum(1 for j in jobs if not (PROJECT / j['done']).exists() and (j['name'] not in receipts or j['name'] in active))
            pending = [j for j in jobs if j['name'] not in receipts]
            if not pending:
                continue
            if len(pending) > budget:
                if not name.startswith('val_'):
                    budget = 0  # keep cohort order; nothing later may overtake
                continue
            for job in pending:
                receipts[job['name']] = submit(job)
                budget -= 1
                tmp = path.with_suffix('.tmp')
                tmp.write_text(json.dumps(receipts, indent=2) + '\n')
                tmp.replace(path)
                print(time.strftime('%H:%M:%S'), 'submitted', job['name'], receipts[job['name']], flush=True)
    return open_jobs


def status():
    path = ROOT / 'receipts.json'
    receipts = json.loads(path.read_text()) if path.exists() else {}
    active = listing()
    counts = {}
    for name, jobs in full_plan():
        for job in jobs:
            state = 'DONE' if (PROJECT / job['done']).exists() else ('active' if job['name'] in active else ('ENDED_NOT_DONE' if job['name'] in receipts else 'queued'))
            if (PROJECT / job['done']).parent.joinpath('FAILED.json').exists():
                state = 'FAILED'
            counts[state] = counts.get(state, 0) + 1
            if state not in ('DONE',) or '-v' in sys.argv:
                print('%-20s %-40s %-14s %s' % (name, job['name'], state, receipts.get(job['name'], '')))
    print(counts)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'status'
    if mode == 'gen-t1':
        gen_t1(sys.argv[2])
    elif mode == 'gen-profile':
        gen_profile(*sys.argv[2:4])
    elif mode == 'gen-t2':
        gen_t2(sys.argv[2], sys.argv[3], *sys.argv[4:5])
    elif mode == 'tick':
        print('open', tick())
    elif mode == 'status':
        status()
    elif mode == 'loop':
        # Ends when nothing is waiting to be submitted and nothing submitted is still active (two quiet ticks).
        quiet = 0
        while not (ROOT / 'STOP_QUEUE').exists() and quiet < 2:
            try:
                quiet = quiet + 1 if tick() == 0 else 0
            except Exception as exc:
                print('tick error', repr(exc), flush=True)
            time.sleep(30)
