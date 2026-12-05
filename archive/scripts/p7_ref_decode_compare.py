"""P7-ref: grade vLLM reference answers and compare free-running outcomes with existing engine records (CPU)."""
from __future__ import annotations
import argparse, json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vllm', type=Path, default=Path('results/P7_ref/vllm_decode')); p.add_argument('--out', type=Path, default=Path('results/P7_ref/decode_compare.json'))
    p.add_argument('--workload', type=Path, default=Path('results/P2/real_workload_1p7b/workload.json'))
    p.add_argument('--engine', nargs='+', default=['b8_base=results/P4_astra/real_b8_r1/b8_bf16_full', 'b8_base_repeat=results/P4_astra/real_b8_r2/b8_bf16_full',
                                                   'b16_base=results/P4_astra/real_b16_r1/b16_bf16_full', 'b8_w4_alone=results/P4_astra/real_b8_r1/b8_w4_full',
                                                   'b8_w4_sparse=results/P4_astra/real_b8_r1/b8_w4_sparse', 'b8_sparse=results/P4_astra/real_b8_r1/b8_bf16_sparse'])
    a = p.parse_args()
    import numpy as np
    from transformers import AutoTokenizer
    from qspec.real_workload import grade_completion
    w = json.loads((PROJECT / a.workload).read_text()); entries = {e['observation_id']: e for e in w['entries']}
    snap = PROJECT / 'hf_cache/hub' / ('models--' + w['model'].replace('/', '--')) / 'snapshots' / w['model_revision']
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True); problems = sorted({e['problem_id'] for e in entries.values()})
    def rows_engine(path):
        out = []
        for line in (PROJECT / path / 'records.jsonl').read_text().splitlines():
            r = json.loads(line)
            if r['entry'].get('scored') and r['entry']['observation_id'] in entries:
                g = r['grade']; out.append(dict(problem=g['problem_id'], correct=bool(g['correct']), cut=bool(g['truncated']), tokens=len(r['output_ids']), ids=r['output_ids']))
        return out
    def rows_vllm(path):
        out = []
        for line in path.read_text().splitlines():
            r = json.loads(line); e = entries[r['observation_id']]; reason = {'stop': 'eos', 'length': 'cap'}[r['vllm_finish']]
            g = grade_completion(e, r['output_ids'], finish_reason=reason, tokenizer=tok)
            out.append(dict(problem=g['problem_id'], correct=bool(g['correct']), cut=bool(g['truncated']), tokens=len(r['output_ids']), ids=r['output_ids']))
        return out
    arms = {}
    for spec in a.engine:
        name, path = spec.split('=')
        if (PROJECT / path / 'records.jsonl').exists(): arms[name] = rows_engine(path)
    seedsets = [rows_vllm(f) for f in sorted((PROJECT / a.vllm).glob('seedset_*.jsonl'))]
    for name, rows in list(arms.items()) + [(f'vllm{k}', r) for k, r in enumerate(seedsets)]:
        if len(rows) != len(entries): raise ValueError(f'{name}: expected {len(entries)} scored answers, got {len(rows)}')
    def per_problem(rows, key):
        f = (lambda r: float(np.log(r['tokens']))) if key == 'log_tokens' else (lambda r: float(r[key]))
        return np.array([np.mean([f(r) for r in rows if r['problem'] == q]) for q in problems])
    rng = np.random.default_rng(0); flips = rng.choice([-1., 1.], size=(100000, len(problems))); boot = rng.integers(0, len(problems), size=(20000, len(problems)))
    def compare(x_rows, y_rows):
        res = {}
        for key in ('correct', 'cut', 'log_tokens'):
            d = per_problem(x_rows, key) - per_problem(y_rows, key); obs = d.mean(); null = (flips * d).mean(1)
            res[key] = dict(difference=float(obs), p=float((np.abs(null) >= abs(obs) - 1e-12).mean()), ci95=[float(v) for v in np.quantile(d[boot].mean(1), [.025, .975])])
        return res
    def unigram(rows):
        c = Counter(t for r in rows for t in r['ids']); return c, sum(c.values())
    def jsd(x_rows, y_rows):
        (a_, na), (b_, nb) = unigram(x_rows), unigram(y_rows); total = 0.
        for t in set(a_) | set(b_):
            pa, pb = a_[t] / na, b_[t] / nb; m = (pa + pb) / 2
            total += (pa * np.log2(pa / m) if pa else 0.) / 2 + (pb * np.log2(pb / m) if pb else 0.) / 2
        return float(total)
    pooled = [r for s in seedsets for r in s]
    describe = lambda rows: dict(answers=len(rows), correct=sum(r['correct'] for r in rows), cut_off=sum(r['cut'] for r in rows), mean_tokens=float(np.mean([r['tokens'] for r in rows])),
                                 median_tokens=float(np.median([r['tokens'] for r in rows])))
    result = dict(scope='Free-running outcomes; cannot show equivalence', threshold=.05 / 3,
                  describe={**{n: describe(r) for n, r in arms.items()}, **{f'vllm_seedset_{k}': describe(r) for k, r in enumerate(seedsets)}, 'vllm_pooled': describe(pooled)},
                  engine_vs_vllm_pooled={n: dict(compare(r, pooled), unigram_jsd_bits=jsd(r, pooled)) for n, r in arms.items()},
                  vllm_seedset_vs_seedset={f'{i}_vs_{j}': dict(compare(seedsets[i], seedsets[j]), unigram_jsd_bits=jsd(seedsets[i], seedsets[j]))
                                           for i in range(len(seedsets)) for j in range(i + 1, len(seedsets))},
                  vllm_seedset_vs_other_two={str(i): dict(compare(seedsets[i], [r for j, s in enumerate(seedsets) if j != i for r in s]),
                                                           unigram_jsd_bits=jsd(seedsets[i], [r for j, s in enumerate(seedsets) if j != i for r in s])) for i in range(len(seedsets))})
    base = result['engine_vs_vllm_pooled'].get('b8_base')
    if base: result['C9_no_detected_difference_b8_base'] = all(base[k]['p'] >= .05 / 3 for k in ('correct', 'cut', 'log_tokens'))
    (PROJECT / a.out).write_text(json.dumps(result, indent=1) + '\n'); print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
