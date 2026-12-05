"""Queue validation companions around the actual switches of the table-controller evaluation runs (repeat 1)."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import q
C = 'code_p6_run2'
out = []
windows = {}
for trace in ('eval_a', 'eval_b'):
    source = 'e3_%s_r1_table' % trace
    rows = [json.loads(line) for line in (q.ROOT / source / 'adaptive/boundaries.jsonl').open()]
    found = {}
    for i in range(1, len(rows)):
        a, b = rows[i - 1], rows[i]
        if b['transitional'] and not a['transitional'] and 'to_sparse' not in found:
            found['to_sparse'] = i
        if a['realized'].startswith('sparse') and b['realized'].startswith('full') and not b['transitional'] and 'to_full' not in found:
            found['to_full'] = i
    for direction, index in found.items():
        start = max(0, index - 5)
        name = '%s_%s' % (source, direction)
        dest = q.ROOT / 'validation' / name
        windows[name] = dict(switch_boundary=index, start=start, boundaries=12, active_before=rows[index - 1]['active'], active_after=rows[index]['active'])
        out.append((('e3_evalval_' + name), [dict(name='val_' + name, done=str(dest / 'TRACE_COMPLETE'), arm='validation', code=C,
                   args=[C + '/scripts/run_isolated_jit.py', '--', C + '/scripts/trace_adaptive_replay.py', '--source', str(q.ROOT / source), '--out', str(dest),
                         '--start-boundary', str(start), '--boundaries', '12', '--held-state'])]))
(q.ROOT / 'queue.d/18_e3evalval.json').write_text(json.dumps(out, indent=1) + '\n')
(q.ROOT / 'e3_eval_windows.json').write_text(json.dumps(windows, indent=1) + '\n')
print(windows)
