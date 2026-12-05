"""Freeze E3 traces: disjoint training / evaluation problem sets from MATH-500, closed-loop phases. CPU only."""
import json
import random
import re
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / 'code_astra_p6'))
from qspec_archive.adaptive import build_trace, fp
from qspec.data import load_benchmark, format_prompt
from transformers import AutoTokenizer

SEED = 20261128
PER_LEVEL = {12: 15, 3: 15, 4: 15, 5: 15}   # levels 1-2 pooled


def norm(text):
    return re.sub(r'\s+', ' ', text.strip().lower())


def main():
    base = json.loads((PROJECT / 'results/P2/real_workload_8b/workload.json').read_text())
    used = {}
    for label, path in (('P2 real workload', 'results/P2/real_workload_8b/workload.json'), ('P5 workload', 'results/P5_astra/workload/workload.json'),
                        ('E1 pilot', 'results/P6_astra/pilot.json')):
        for e in json.loads((PROJECT / path).read_text())['entries']:
            used.setdefault(e['problem_id'], label)
    problems = {name: load_benchmark(name, cache_dir=PROJECT / 'hf_cache') for name in ('math500', 'aime2024', 'aime2025')}
    used_text = {norm(p.problem) for rows in problems.values() for p in rows if p.problem_id in used}
    snapshot = PROJECT / 'hf_cache/hub/models--Qwen--Qwen3-8B/snapshots' / base['model_revision']
    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    eligible = {12: [], 3: [], 4: [], 5: []}
    for p in sorted(problems['math500'], key=lambda p: p.problem_id):
        if p.problem_id in used or norm(p.problem) in used_text:
            continue
        ids = list(format_prompt(p, tok, tokenize=True))
        if len(ids) > 249:
            continue
        level = p.meta['level']
        eligible[12 if level <= 2 else level].append(dict(problem_id=p.problem_id, dataset='math500', dataset_revision=p.meta['revision'],
                                                          level=level, prompt_token_ids=ids, gold_answer=p.gold_answer))
    rng = random.Random(SEED)
    sets = {'train': [], 'eval_a': [], 'eval_b': []}
    for key, count in PER_LEVEL.items():
        rows = eligible[key][:]
        rng.shuffle(rows)
        if len(rows) < 3 * count:
            raise ValueError(f'Not enough unused level {key} problems: {len(rows)}')
        for i, name in enumerate(sets):
            sets[name] += rows[i * count:(i + 1) * count]
    ids = {name: {e['problem_id'] for e in rows} for name, rows in sets.items()}
    assert not (ids['train'] & ids['eval_a']) and not (ids['train'] & ids['eval_b']) and not (ids['eval_a'] & ids['eval_b'])
    assert not any(pid in used for group in ids.values() for pid in group)

    def observations(name, rows, reps=2):
        out = []
        for rep in range(reps):
            for e in rows:
                seed = int(fp([name, e['problem_id'], rep])[:8], 16)
                cap_rng = random.Random(seed)
                cap = 1024 if e['level'] <= 2 or cap_rng.random() < .5 else 2048
                out.append(dict(e, source_seed=seed, source_sample_idx=rep, sample_idx=rep, seed=seed, cap=cap,
                                observation_id=fp([name, e['problem_id'], rep])[:20]))
        random.Random(int(fp([name, 'order'])[:8], 16)).shuffle(out)
        return out

    out = ROOT / 'traces'
    out.mkdir(exist_ok=True)
    note = ('MATH-500 problems unused by P2/P5 workloads and the E1 pilot (problem id and normalized text), 15 per level group '
            '(1-2, 3, 4, 5), two seeds each; caps 1024 for levels 1-2 and a seeded 1024/2048 split otherwise. Sets train/eval_a/eval_b are disjoint by problem.')
    def freeze(name, entries, phases):
        trace = build_trace(base, entries, phases, name, note)
        dest = out / (name + '.json')
        if dest.exists() and json.loads(dest.read_text()) != trace:
            raise ValueError('Changed frozen trace ' + name)
        dest.write_text(json.dumps(trace) + '\n')
        print(name, len(entries), phases, trace['fingerprint'], flush=True)
        return trace['fingerprint']
    prints = {}
    train = observations('p6-train', sets['train'])
    for n, count in ((4, 16), (8, 32), (16, 64), (32, 120)):
        prints[f'train_n{n}'] = freeze(f'train_n{n}', train[:count], [dict(concurrency=n, requests=count)])
    prints['train_mix'] = freeze('train_mix', train, [dict(concurrency=32, requests=40), dict(concurrency=4, requests=8), dict(concurrency=16, requests=24),
                                                    dict(concurrency=8, requests=16), dict(concurrency=32, requests=32)])
    prints['smoke'] = freeze('smoke', train[:24], [dict(concurrency=8, requests=8), dict(concurrency=4, requests=4), dict(concurrency=16, requests=12)])
    prints['eval_a'] = freeze('eval_a', observations('p6-eval-a', sets['eval_a']),
                              [dict(concurrency=4, requests=8), dict(concurrency=8, requests=16), dict(concurrency=16, requests=32), dict(concurrency=32, requests=64)])
    prints['eval_b'] = freeze('eval_b', observations('p6-eval-b', sets['eval_b']),
                              [dict(concurrency=32, requests=40), dict(concurrency=4, requests=8), dict(concurrency=16, requests=24),
                               dict(concurrency=8, requests=16), dict(concurrency=32, requests=32)])
    (out / 'split.json').write_text(json.dumps(dict(seed=SEED, excluded={k: v for k, v in sorted(used.items())},
        sets={name: sorted(group) for name, group in ids.items()}, eligible={str(k): len(v) for k, v in eligible.items()},
        fingerprints=prints, note=note), indent=1) + '\n')


if __name__ == '__main__':
    main()
