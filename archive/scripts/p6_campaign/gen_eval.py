"""Queue the gated E3 evaluation once the table is frozen: per held-out trace and repeat, five fixed arms plus the table controller."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import q
C = 'code_p6_run2'
G = 'results/P5_astra/native_gate_8b/capacity_kernel_gate/result.json,results/P6_astra/native_8b_k6/capacity_kernel_gate/result.json'
table = json.loads((q.ROOT / 'e3_table.json').read_text())['controller']


def adaptive(name, trace, controller):
    args = [C + '/scripts/run_isolated_jit.py', '--', C + '/scripts/benchmark_adaptive.py', '--trace', 'results/P6_astra/traces/%s.json' % trace,
            '--controller', json.dumps(controller, separators=(',', ':')), '--ks', '4,6', '--native-gates', G, '--timing-only', '--out', str(q.ROOT / name)]
    return dict(name=name, args=args, done=str(q.ROOT / name / 'DONE'), arm='adaptive', code=C)


S = [('off', dict(type='fixed', setting='off')), ('full4', dict(type='fixed', setting='full:4')), ('full6', dict(type='fixed', setting='full:6')),
     ('s204', dict(type='fixed', setting='sparse:4')), ('s206', dict(type='fixed', setting='sparse:6')), ('table', table)]
out = []
for rep in (1, 2):
    for trace in ('eval_a', 'eval_b'):
        jobs = [adaptive('e3_%s_r%d_%s' % (trace, rep, label), trace, controller) for label, controller in S]
        out.append(('e3_%s_r%d' % (trace, rep), jobs if rep % 2 else jobs[::-1]))
(q.ROOT / 'queue.d/17_e3eval.json').write_text(json.dumps(out, indent=1) + '\n')
print(len(out), 'cohorts')
