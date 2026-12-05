"""Freeze the E3 lookup table from adaptive-engine calibration runs on TRAINING traces (problems disjoint from eval_a / eval_b).

Rule, declared before the calibration data at 4/8/16 active were seen:
  * load bins: active <= 6 -> level 4; <= 12 -> level 8; <= 24 -> level 16; else level 32 (declared extrapolation above 32: level 32);
  * score of a setting in a cell = tokens / seconds summed over that cell's round boundaries with occupancy equal to the level
    (admission prefill inside a boundary is counted), over every available repeat;
  * context bins (median cached context of the active requests): < 768, 768-1535, >= 1536. A context split is used at a level only
    if, in every repeat separately, the best setting differs between bins and the split gains at least 1% over the best single
    setting of that level; otherwise the level uses one setting chosen on all its boundaries;
    Target-only ("off") boundaries last until a completion, so "off" is scored per level only and context bins compare the
    four speculative settings (measurement limitation found when the rule was first run; "off" is not competitive at any level);
  * ties: settings within 1% of the cell maximum are tied; among tied settings prefer the one tied in the most cells, then full
    attention over sparse (no transitional round), then the longer draft; "off" only if strictly best by more than 1%.
"""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
LEVELS = (4, 8, 16, 32)
BINS = ((0, 768), (768, 1536), (1536, 10 ** 9))
SETTINGS = {'off': 'off', 'full4': 'full:4', 'full6': 'full:6', 's204': 'sparse:4', 's206': 'sparse:6'}


def cells(repeats):
    data = {}
    for n in LEVELS:
        for rep in repeats:
            for label, setting in SETTINGS.items():
                run = ROOT / ('e3_cal_n%d_r%d_%s' % (n, rep, label))
                if not (run / 'DONE').exists():
                    continue
                result = json.loads((run / 'adaptive/result.json').read_text())
                data.setdefault((n, rep, setting), dict(overall=result['tokens_per_second'], bins={}, all=[0, 0.]))
                entry = data[(n, rep, setting)]
                for line in (run / 'adaptive/boundaries.jsonl').open():
                    b = json.loads(line)
                    if b['active'] != n or b['realized'] != setting:
                        continue
                    for i, (lo, hi) in enumerate(BINS):
                        if lo <= b['median_context'] < hi:
                            cell = entry['bins'].setdefault(i, [0, 0.])
                            cell[0] += b['tokens']
                            cell[1] += b['seconds']
                    entry['all'][0] += b['tokens']
                    entry['all'][1] += b['seconds']
    return data


def rate(pairs):
    tokens = sum(p[0] for p in pairs)
    seconds = sum(p[1] for p in pairs)
    return tokens / seconds if seconds > 0 else None


def tied(scores):
    best = max(scores.values())
    out = [s for s, v in scores.items() if v >= best * .99]
    if 'off' in out and len(out) > 1 and scores['off'] < max(v for s, v in scores.items() if s != 'off') * 1.01:
        out.remove('off')
    return out


def main(repeats):
    data = cells(repeats)
    level_scores, bin_scores, per_repeat = {}, {}, {}
    for n in LEVELS:
        level_scores[n] = {s: rate([data[(n, r, s)]['all'] for r in repeats if (n, r, s) in data]) for s in SETTINGS.values()}
        if any(v is None for v in level_scores[n].values()):
            raise ValueError('Calibration incomplete at level %d' % n)
        for i in range(len(BINS)):
            scores = {s: rate([data[(n, r, s)]['bins'][i] for r in repeats if (n, r, s) in data and i in data[(n, r, s)]['bins']]) for s in SETTINGS.values()}
            scores = {s: v for s, v in scores.items() if s != 'off'}
            if all(v is not None for v in scores.values()):
                bin_scores[(n, i)] = scores
        for r in repeats:
            per_repeat[(n, r)] = {i: {s: rate([data[(n, r, s)]['bins'][i]]) for s in SETTINGS.values() if s != 'off' and (n, r, s) in data and i in data[(n, r, s)]['bins']} for i in range(len(BINS))}
    ties = {n: tied(level_scores[n]) for n in LEVELS}
    count = {s: sum(s in t for t in ties.values()) for s in SETTINGS.values()}
    def prefer(options):
        return max(options, key=lambda s: (count[s], s.startswith('full'), int(s.split(':')[1]) if ':' in s else 0))
    choice = {n: prefer(ties[n]) for n in LEVELS}
    splits = {}
    for n in LEVELS:
        bins = [i for i in range(len(BINS)) if (n, i) in bin_scores]
        if len(bins) < 2:
            continue
        best_by_bin = {i: max(bin_scores[(n, i)], key=bin_scores[(n, i)].get) for i in bins}
        consistent = all(all(per_repeat[(n, r)][i] and max(per_repeat[(n, r)][i], key=per_repeat[(n, r)][i].get) == best_by_bin[i] for i in bins) for r in repeats)
        seconds = {i: sum(data[(n, r, choice[n])]['bins'][i][1] for r in repeats if i in data[(n, r, choice[n])]['bins']) for i in bins}
        total = sum(seconds.values())
        # Harmonic gain of the split over the single level choice, weighted by the time the level choice spends in each bin.
        single = sum(seconds[i] * bin_scores[(n, i)][choice[n]] for i in bins) / total
        split = sum(seconds[i] * bin_scores[(n, i)][best_by_bin[i]] for i in bins) / total
        splits[n] = dict(best_by_bin={str(i): best_by_bin[i] for i in bins}, consistent_in_every_repeat=consistent, gain=split / single - 1,
                         used=bool(consistent and len(set(best_by_bin.values())) > 1 and split / single - 1 >= .01))
    rows = []
    bounds = {4: 6, 8: 12, 16: 24, 32: None}
    for n in LEVELS:
        if splits.get(n, {}).get('used'):
            bins = sorted(int(i) for i in splits[n]['best_by_bin'])
            for i in bins[:-1]:
                rows.append(dict(max_active=bounds[n], max_context=BINS[i][1] - 1, setting=splits[n]['best_by_bin'][str(i)]))
            rows.append(dict(max_active=bounds[n], max_context=None, setting=splits[n]['best_by_bin'][str(bins[-1])]))
        else:
            rows.append(dict(max_active=bounds[n], max_context=None, setting=choice[n]))
    if rows[-1]['max_active'] is not None or rows[-1]['max_context'] is not None:
        raise ValueError('Table must end with an unbounded row')
    table = dict(type='table', rows=rows)
    out = dict(controller=table, rule=__doc__, repeats=list(repeats), levels={str(n): dict(scores=level_scores[n], tied=ties[n], choice=choice[n],
               overall_run_tps={s: [data[(n, r, s)]['overall'] for r in repeats if (n, r, s) in data] for s in SETTINGS.values()}) for n in LEVELS},
               context_bins=[list(b) for b in BINS], bin_scores={'%d|%d' % k: v for k, v in bin_scores.items()}, context_splits={str(k): v for k, v in splits.items()},
               distinct_settings=sorted({r['setting'] for r in rows}))
    return out


if __name__ == '__main__':
    repeats = tuple(int(x) for x in sys.argv[2:]) or (1,)
    out = main(repeats)
    if sys.argv[1] != '-':
        path = ROOT / sys.argv[1]
        if path.exists():
            raise SystemExit('Refusing to overwrite a frozen table: ' + str(path))
        path.write_text(json.dumps(out, indent=1) + '\n')
    for n, level in out['levels'].items():
        print(n, {s: round(v, 1) for s, v in level['scores'].items()}, 'tied', level['tied'], '->', level['choice'], '| run tps', {s: [round(x) for x in v] for s, v in level['overall_run_tps'].items()})
    for key, value in sorted(out['bin_scores'].items()):
        print(' bin', key, {s: round(v, 1) for s, v in value.items()})
    print(out['context_splits'])
    print(json.dumps(out['controller']))
