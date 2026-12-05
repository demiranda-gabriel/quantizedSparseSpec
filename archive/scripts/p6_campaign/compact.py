"""Compact per-cell table (two repeats side by side) from an e1/e2 report JSON, plus decode-only ratios. json only."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent


def decode_only(run, unit):
    total = prefill = 0.
    for line in (ROOT / run / unit / 'iterations.jsonl').open():
        row = json.loads(line)
        if row['phase'] == 'prefill':
            prefill += row['wall_seconds']
    result = json.loads((ROOT / run / unit / 'result.json').read_text())
    return result['output_tokens'] / (result['seconds'] - prefill), prefill / result['seconds']


def main(name):
    rows = [r for r in json.loads((ROOT / (name + '_report.json')).read_text()) if 'all_tps' in r and r['kind'] == 'timing']
    cells = {}
    for r in rows:
        cells.setdefault((r['workload'], r['temperature'], r['batch'], r['cap'], r['group'], r['arm'], r['k']), []).append(r)
    lines = ['| Workload | T | B | Cap | Setting | k | All tok/s (r1 / r2) | Scored tok/s (r1 / r2) | All/base | Scored/base | Decode-only/base | Prefill share | E[R] | Capped of scored | Validation |',
             '|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    pair = lambda values, fmt='%.0f': ' / '.join(fmt % v if v is not None else '—' for v in values)
    for key in sorted(cells, key=lambda k: (k[0], k[1], k[2], k[3], k[4], k[5] != 'bf16_full', k[5], k[6] or 0)):
        group = sorted(cells[key], key=lambda r: r['repeat'])
        workload, temperature, batch, cap, _, arm, k = key
        dec, share = [], []
        for r in group:
            unit = 'b%d_%s' % (batch, arm)
            d, s = decode_only(r['run'], unit)
            if r['base']:
                bd, _ = decode_only(r['base'], 'b%d_bf16_full' % batch)
                dec.append(d / bd)
            share.append(100 * s)
        if arm in ('bf16_full', 'w4_full'):
            validation = 'tokens r1=r2: ' + group[0]['token_equality'].split(' ')[0] if len(group) > 1 else 'single run'
        else:
            validation = '; '.join('replay %s, held %s' % (r['cpu_replay'].replace('PASS ', 'PASS ('), r['held']) + (')' if 'PASS' in r['cpu_replay'] else '') for r in group)
        lines.append('| %s | %s | %d | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            workload.replace('.json', '').replace('workload', 'math'), temperature, batch, cap, {'bf16_full': 'base', 'w4_full': '4-bit', 'w4_sparse': '4-bit + sparse 20%'}[arm], k or '—',
            pair([r['all_tps'] for r in group]), pair([r['scored_tps'] for r in group]), pair([r['all_ratio'] for r in group], '%.3f'),
            pair([r['scored_ratio'] for r in group], '%.3f'), pair(dec, '%.3f') if arm != 'bf16_full' else '1', pair(share, '%.0f%%'),
            pair([r['E_R'] for r in group], '%.2f') if arm != 'bf16_full' else '—', pair([r['capped'] for r in group], '%d') + ' of %d' % group[0]['scored'], validation))
    (ROOT / (name + '_compact.md')).write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1])
