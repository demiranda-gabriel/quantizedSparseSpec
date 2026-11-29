"""P7-ref: reference free-running decoding of the real Qwen3-1.7B workload with vLLM bf16 (GPU, vllm environment). Token ids only; grading is a CPU step."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT
from qspec.sparsespec_build import assert_compute_node


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workload', type=Path, default=Path('results/P2/real_workload_1p7b/workload.json'))
    p.add_argument('--out', type=Path, required=True); p.add_argument('--seed-sets', type=int, default=3); p.add_argument('--base-seed', type=int, default=20261129)
    a = p.parse_args(); assert_compute_node()
    from vllm import LLM, SamplingParams
    w = json.loads((PROJECT / a.workload).read_text()); s = w['sampling']; out = PROJECT / a.out; out.mkdir(parents=True, exist_ok=True)
    cache = PROJECT / 'hf_cache/hub' / ('models--' + w['model'].replace('/', '--')) / 'snapshots' / w['model_revision']
    entries = w['entries']; context = max(len(e['prompt_token_ids']) for e in entries) + s['max_new_tokens'] + 8
    llm = LLM(model=str(cache), dtype='bfloat16', max_model_len=context, gpu_memory_utilization=.9, seed=a.base_seed, trust_remote_code=False, max_num_seqs=64)
    for k in range(a.seed_sets):
        params = [SamplingParams(n=1, temperature=s['temperature'], top_p=s['top_p'], top_k=s['top_k'], repetition_penalty=1.0, max_tokens=s['max_new_tokens'],
                                 seed=a.base_seed + 1000 * k + i, skip_special_tokens=False) for i in range(len(entries))]
        t = time.monotonic(); res = llm.generate([{'prompt_token_ids': e['prompt_token_ids']} for e in entries], params, use_tqdm=False)
        with (out / f'seedset_{k}.jsonl').open('w') as f:
            for e, r in zip(entries, res):
                o = r.outputs[0]; ids = list(o.token_ids)
                f.write(json.dumps(dict(observation_id=e['observation_id'], problem_id=e['problem_id'], output_ids=ids, vllm_finish=o.finish_reason)) + '\n')
        print('seed set', k, 'done', round(time.monotonic() - t, 1), 's', flush=True)
    (out / 'DONE').write_text('vLLM reference decoding complete.\n')


if __name__ == '__main__':
    main()
