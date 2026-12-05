"""Freeze the E2 workloads: ungraded code and prose prompts, and the math cohort at other temperatures. CPU only."""
import json
import random
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / 'code_astra_p6'))
from qspec.real_workload import fp
import pyarrow.parquet as pq
from transformers import AutoTokenizer

MATH = json.loads((PROJECT / 'results/P2/real_workload_8b/workload.json').read_text())
KEEP = ('schema_version', 'model', 'model_revision', 'eos_ids', 'sampling', 'throughput_policy', 'refill_policy')


def freeze(name, value):
    value.pop('fingerprint', None)
    value['fingerprint'] = fp(value)
    dest = ROOT / (name + '.json')
    if dest.exists() and json.loads(dest.read_text()) != value:
        raise ValueError('Changed frozen workload ' + name)
    dest.write_text(json.dumps(value, indent=2) + '\n')
    lengths = [len(e['prompt_token_ids']) for e in value['entries']]
    print(name, len(value['entries']), min(lengths), max(lengths), value['sampling']['temperature'], value['fingerprint'], flush=True)


def ungraded(name, dataset, revision, rows, tok, policy):
    entries = []
    for ident, text in rows:
        ids = list(tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=True, add_generation_prompt=True, enable_thinking=True))
        seed = int(fp([name, ident, 0])[:8], 16)
        entries.append(dict(dataset=dataset, problem_id=ident, dataset_revision=revision, prompt_token_ids=ids, source_seed=seed,
                            source_sample_idx=0, sample_idx=0, seed=seed, observation_id=fp([name, ident, 0])[:20]))
    value = {key: MATH[key] for key in KEEP}
    value.update(graded=False, entries=entries, unique_problems=len(entries), prompt_policy=policy,
                 accuracy_policy='Ungraded: termination and token accounting only')
    freeze(name, value)


def main():
    snapshot = PROJECT / 'hf_cache/hub/models--Qwen--Qwen3-8B/snapshots' / MATH['model_revision']
    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    rng = random.Random(20261128)
    source = json.loads((ROOT / 'humaneval_source.json').read_text())
    table = pq.read_table(PROJECT / 'hf_cache/hub/datasets--openai--openai_humaneval/snapshots' / source['revision'] / source['file']).to_pylist()
    rows = sorted(table, key=lambda r: r['task_id'])
    picked = rng.sample(rows, 30)
    ungraded('e2_code', 'humaneval', source['revision'],
             [(r['task_id'], 'Complete the following Python function. Return the full function in one code block.\n\n```python\n' + r['prompt'] + '```') for r in picked],
             tok, '30 seeded HumanEval tasks (public test split); user message asks for the completed function; thinking enabled; one seed each')
    chat = PROJECT / 'hf_cache/hub/datasets--HuggingFaceH4--ultrachat_200k/snapshots'
    snap = sorted(chat.iterdir())[0]
    path = next((snap / 'data').glob('test_sft-*.parquet'))
    table = pq.read_table(path).to_pylist()
    rows = sorted(table, key=lambda r: r['prompt_id'])
    candidates = [r for r in rows if 20 <= len(r['messages'][0]['content']) <= 1200 and r['messages'][0]['role'] == 'user']
    picked = rng.sample(candidates, 30)
    ungraded('e2_prose', 'ultrachat_200k:test_sft', snap.name, [(r['prompt_id'], r['messages'][0]['content']) for r in picked], tok,
             '30 seeded first user turns from UltraChat test_sft. GPTQ calibration drew 256 shuffled train_sft rows (seed 0); test_sft is a disjoint split, so no calibration row is used. Thinking enabled; one seed each')
    for label, temperature in (('t10', 1.0), ('t03', .3)):
        value = json.loads(json.dumps(MATH))
        value['sampling'] = dict(value['sampling'], temperature=temperature)
        value['prompt_policy'] = MATH['prompt_policy'] + f'; P6 E2: same observations and seeds at temperature {temperature}'
        freeze('e2_math_' + label, value)


if __name__ == '__main__':
    main()
