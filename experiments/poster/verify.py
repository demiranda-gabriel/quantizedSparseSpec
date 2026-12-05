"""Check the poster's speed and accuracy numbers against the committed results. No GPU, standard library only.

Usage, from the repository root:
    python3 experiments/poster/verify.py              recompute the poster's numbers from the data files
    python3 experiments/poster/verify.py --figures    also rebuild the figures and compare the plotted values
                                                      (run it inside an environment with matplotlib and numpy)

Each check recomputes one number from experiments/poster/data/ with a few lines of plain Python, independently
of the plotting code, and compares it with the value printed on the poster. The script exits with status 1 if
any check fails. To change the data and see a check fail is a fair test that it is not vacuous.

What is checked: the nine cost ratios of panel 1, the best draft and speedup of the 15 cells of panel 4, the
three headline speedups and the sparse-attention range of panel 3, the four bars of panel 5, the twelve bars
of panel 6 and their noise band, the Qwen3-1.7B range, and the count of measured and validated runs.
What is not checked here: the individual points of panels 2 and 3 (only --figures covers them, by comparing
with values saved by the same plotting code), the setup facts (problems, seeds, sampling settings, hardware),
and numbers quoted from other papers. The speedups are read from column ratio_all of the table; rebuilding
that column from run directories is the job of build_table.py and needs the runs themselves.

Definitions
    speedup of a run   tokens per second / tokens per second of the full model in the same cohort (column ratio_all)
    speedup of a draft mean over the two repeats, at one (batch, cap, setting, draft length)
    best draft         the (setting, draft length) with the highest mean speedup at one (batch, cap)
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
REPO = HERE.parents[1]
M8, M17 = 'Qwen/Qwen3-8B', 'Qwen/Qwen3-1.7B'
PANEL = ((32, 1024), (16, 4096), (8, 8192))            # the three workloads of panels 1 and 3
NAMES = {'q4': '4-bit weights', 'sparse20': 'sparse attention', 'q4_sparse20': '4-bit + sparse'}
RESULTS = []


def check(where, claim, got, expected, tol=0.0):
    """Record one comparison. Numbers are compared after rounding to the precision printed on the poster."""
    ok = abs(got - expected) <= tol + 1e-9 if isinstance(expected, (int, float)) else got == expected
    RESULTS.append((ok, where, claim, got, expected))


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def load_grid():
    rows = []
    for r in csv.DictReader(open(DATA / 'grid.csv')):
        r['batch'], r['cap'] = int(r['batch']), int(r['cap'])
        r['k'] = int(r['k']) if r['k'] else None
        for c in ('ratio_all', 't_base_step_ms', 't_draft_step_ms'):
            r[c] = float(r[c]) if r[c] else None
        rows.append(r)
    return rows


def draft_speedups(rows, model, batch, cap):
    """{(setting, k): mean speedup over the repeats} for one workload."""
    runs = defaultdict(list)
    for r in rows:
        if (r['model'], r['batch'], r['cap']) == (model, batch, cap) and r['k'] and r['ratio_all']:
            runs[(r['setting'], r['k'])].append(r['ratio_all'])
    return {key: mean(v) for key, v in runs.items()}


def best_draft(rows, model, batch, cap):
    s = draft_speedups(rows, model, batch, cap)
    key = max(s, key=s.get)
    return key, s[key]


def panel_1(rows):
    """Step speedup = time of one full-model step / time of one draft step, mean over the instrumented runs."""
    expected = {(32, 1024): (1.78, 1.14, 2.08), (16, 4096): (1.73, 1.20, 2.26), (8, 8192): (1.80, 1.19, 2.34)}
    for (batch, cap), values in expected.items():
        for setting, value in zip(('q4', 'sparse20', 'q4_sparse20'), values):
            got = mean(r['t_base_step_ms'] / r['t_draft_step_ms'] for r in rows
                       if (r['model'], r['batch'], r['cap'], r['setting']) == (M8, batch, cap, setting) and r['t_draft_step_ms'])
            check('panel 1', 'step speedup, %s, batch %d, answers <= %d' % (NAMES[setting], batch, cap), round(got, 2), value)


def panel_4(rows):
    """Best draft, its length and its speedup for each of the 15 measured workloads."""
    expected = {
        (32, 1024): ('q4', 7, 1.15), (24, 1024): ('q4', 4, 1.22), (24, 2048): ('q4_sparse20', 4, 1.23),
        (16, 1024): ('q4', 6, 1.31), (16, 2048): ('q4_sparse20', 6, 1.27), (16, 4096): ('q4_sparse20', 6, 1.34),
        (8, 1024): ('q4', 6, 1.40), (8, 2048): ('q4', 6, 1.39), (8, 4096): ('q4_sparse20', 6, 1.39),
        (8, 8192): ('q4_sparse20', 7, 1.46), (4, 1024): ('q4', 6, 1.46), (4, 2048): ('q4', 7, 1.42),
        (4, 4096): ('q4', 7, 1.44), (4, 8192): ('q4_sparse20', 7, 1.44), (4, 16384): ('q4_sparse20', 6, 1.46)}
    for (batch, cap), (setting, k, value) in expected.items():
        key, got = best_draft(rows, M8, batch, cap)
        where = 'panel 4, batch %d, answers <= %d' % (batch, cap)
        check(where, 'best draft', '%s, draft length %d' % (NAMES[key[0]], key[1]), '%s, draft length %d' % (NAMES[setting], k))
        check(where, 'speedup', round(got, 2), value)
    return expected


def panel_3_and_takeaways(rows, cells):
    for (batch, cap), value in zip(PANEL, (1.15, 1.34, 1.46)):
        check('panel 3 and takeaway 1', 'best speedup, batch %d, answers <= %d' % (batch, cap),
              round(best_draft(rows, M8, batch, cap)[1], 2), value)
    best = {cell: best_draft(rows, M8, *cell)[1] for cell in cells}
    check('takeaway 1', 'highest speedup at batch 4 to 8', round(max(v for (b, _), v in best.items() if b in (4, 8)), 2), 1.46)
    # Sparse attention alone, at the three workloads of panel 3: range of its mean speedups over the draft lengths.
    alone = [v for cell in PANEL for (s, _), v in draft_speedups(rows, M8, *cell).items() if s == 'sparse20']
    check('takeaway 2', 'sparse attention alone, lowest speedup', round(min(alone), 2), 0.83)
    check('takeaway 2', 'sparse attention alone, highest speedup', round(max(alone), 2), 0.96)
    everywhere = [v for cell in cells for (s, _), v in draft_speedups(rows, M8, *cell).items() if s == 'sparse20']
    check('takeaway 2', 'sparse attention alone is slower than the full model in every workload where it was run',
          max(everywhere) < 1.0, True)
    # "adds to 4-bit once batch x length >= 32k tokens": above the line 4-bit + sparse must be the best draft or
    # within 1% of it; below the line 4-bit alone must be the best.
    for (batch, cap) in cells:
        s = draft_speedups(rows, M8, batch, cap)
        both = max(v for (name, _), v in s.items() if name == 'q4_sparse20')
        alone4 = max(v for (name, _), v in s.items() if name == 'q4')
        if batch * cap >= 32768:
            check('takeaway 2', 'batch %d x %d tokens is above 32k: 4-bit + sparse is best or within 1%%' % (batch, cap),
                  both >= 0.99 * alone4, True)
        else:
            check('takeaway 2', 'batch %d x %d tokens is below 32k: 4-bit alone is best or within 1%%' % (batch, cap),
                  alone4 >= 0.99 * both, True)


def panel_5(rows, cells):
    """Extra speed over one fixed draft (4-bit weights, draft length 6) from choosing the draft per workload."""
    rule, best = [], []
    for batch, cap in cells:
        s = draft_speedups(rows, M8, batch, cap)
        fixed = s[('q4', 6)]
        pick = ('q4_sparse20', 7) if batch * cap >= 32768 else ('q4', 6)
        if pick not in s:                       # draft length 7 was not run at every workload
            pick = ('q4_sparse20', 6)
        rule.append(100 * (s[pick] / fixed - 1))
        best.append(100 * (max(s.values()) / fixed - 1))
    check('panel 5', 'simple rule, mean gain over 15 workloads (%)', round(mean(rule), 1), 2.6)
    check('panel 5', 'upper limit (best draft per workload), mean gain (%)', round(mean(best), 1), 3.4)
    check('takeaway 3', '"about 3%": the simple rule gains between 2.5% and 3.5%', 2.5 <= mean(rule) <= 3.5, True)
    gate = json.load(open(DATA / 'switching_gate.json'))['rows']
    real = mean(100 * r['G'] for r in gate)
    limit = mean(100 * r['oracle_headroom_H'] for r in gate)
    check('panel 5', 'switch while running, real controller, mean gain (%)', round(real, 1), 0.4)
    check('panel 5', 'switch while running, upper limit, mean gain (%)', round(limit, 1), 1.3)
    check('takeaway 3', '"switching on the fly adds under 1%"', real < 1.0, True)


def panel_6():
    """Share of graded answers that are correct, mean over the runs of each setting."""
    acc = [r for r in json.load(open(DATA / 'accuracy.json')) if r['model'] == 'Qwen3-8B' and r['n']]
    expected = {(16, 4096): (37, 37, 34, 36), (8, 8192): (63, 60, 62, 60), (4, 16384): (80, 83, 83, 80)}
    for (batch, cap), values in expected.items():
        for setting, value in zip(('base', 'q4', 'sparse20', 'q4_sparse20'), values):
            runs = [100.0 * r['correct'] / r['n'] for r in acc if (r['batch'], r['cap'], r['setting']) == (batch, cap, setting)]
            check('panel 6', 'correct answers (%%), %s, batch %d, answers <= %d' % (NAMES.get(setting, 'full model'), batch, cap),
                  round(mean(runs)), value)
        base = [r for r in acc if (r['batch'], r['cap'], r['setting']) == (batch, cap, 'base')][0]
        p = base['correct'] / base['n']
        noise = 100 * (p * (1 - p) / base['n']) ** 0.5
        drafts = [mean(100.0 * r['correct'] / r['n'] for r in acc if (r['batch'], r['cap'], r['setting']) == (batch, cap, s))
                  for s in ('q4', 'sparse20', 'q4_sparse20')]
        check('panel 6 and takeaway 1', 'every draft is within one standard error (%.1f points) of the full model, batch %d' % (noise, batch),
              all(abs(d - 100 * p) <= noise for d in drafts), True)


def small_model_and_validation(rows):
    best = [best_draft(rows, M17, b, c)[1] for b, c in ((8, 8192), (16, 8192), (8, 16384))]
    check('takeaway 4', 'Qwen3-1.7B, lowest best speedup over its three workloads', round(min(best), 2), 1.04)
    check('takeaway 4', 'Qwen3-1.7B, highest best speedup', round(max(best), 2), 1.15)
    alone = [v for b, c in ((8, 8192), (16, 8192), (8, 16384)) for (s, _), v in draft_speedups(rows, M17, b, c).items() if s == 'q4']
    check('takeaway 4', '"only with sparse attention": 4-bit alone is slower than the full Qwen3-1.7B', max(alone) < 1.0, True)
    measured = [r for r in rows if r['ratio_all']]
    check('data', 'measured runs in the table', len(measured), 294)
    check('data', 'measured runs whose validation is PASS', sum('PASS' in r['validation'] for r in measured), len(measured))
    check('takeaway 5', 'largest batch x answer cap that was measured (tokens)', max(r['batch'] * r['cap'] for r in measured if r['model'] == M8), 65536)


FIGURES = ('fig_draft_cost', 'fig_accept', 'fig_speedup_vs_k', 'fig_regime_map', 'fig_adaptive', 'fig_accuracy')


def figures():
    """Rebuild the figures into a temporary directory and compare the plotted numbers with the committed ones."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(REPO / 'poster' / 'make_figures.py'), '--out', tmp], check=True, stdout=subprocess.DEVNULL)
        made = sorted(p.name.replace('_values.json', '') for p in Path(tmp).glob('*_values.json'))
        check('figures', 'the six poster figures were rebuilt', made, sorted(FIGURES))
        for new in sorted(Path(tmp).glob('*_values.json')):
            old = REPO / 'poster' / 'figures' / new.name
            check('figures', 'plotted values of %s equal the committed ones' % new.name.replace('_values.json', ''),
                  json.loads(new.read_text()) == json.loads(old.read_text()), True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--figures', action='store_true', help='also rebuild the figures (needs matplotlib and numpy)')
    ap.add_argument('--quiet', action='store_true', help='print only failures and the summary')
    a = ap.parse_args()
    rows = load_grid()
    panel_1(rows)
    cells = list(panel_4(rows))
    panel_3_and_takeaways(rows, cells)
    panel_5(rows, cells)
    panel_6()
    small_model_and_validation(rows)
    if a.figures:
        figures()
    for ok, where, claim, got, expected in RESULTS:
        if not ok or not a.quiet:
            print('%-4s %-34s %s: computed %s, poster %s' % ('ok' if ok else 'FAIL', where, claim, got, expected))
    failed = sum(not r[0] for r in RESULTS)
    print('%d checks, %d failed' % (len(RESULTS), failed))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
