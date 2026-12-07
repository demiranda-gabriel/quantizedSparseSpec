"""Demo worker: one warm engine on one GPU that answers prompts in a loop and streams its tokens to a file.

Started by launch.py (never by hand). It reuses the frozen plan of a finished headline run (the same engine,
proofs and settings as the poster), and replaces only the workload: each turn is a batch of 8 requests built
from the prompt it reads in <session>/requests/. Tokens of request 0 go to <session>/<side>/turn_<id>.jsonl.
"""
from __future__ import annotations
import argparse, json, os, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT, atomic_json
from qspec.sparsespec_build import assert_compute_node
from qspec.sparsespec_check import fingerprint
from qspec.w4_overlay import digest

BATCH = 8
PAGE_LIMIT = 8300          # prompt + answer tokens per request that 8 requests can hold on one 40 GB A100


def strip_thinking(text):
    return re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True); p.add_argument('--side', required=True)
    p.add_argument('--session', type=Path, required=True); a = p.parse_args(); assert_compute_node()
    plan = json.loads(a.plan.read_text()); cfg = plan['config']; unit = plan['units'][0]
    if fingerprint({k: v for k, v in plan.items() if k != 'fingerprint'}) != plan['fingerprint']: raise ValueError('Corrupt plan')
    for name, sha in plan['source_hashes'].items():
        if fingerprint((Path(__file__).resolve().parents[1] / name).read_text()) != sha: raise ValueError('Changed source:' + name)
    for name, sha in cfg['overlay_files'].items():
        if digest(Path(cfg['overlay_path']) / name) != sha: raise ValueError('Changed source overlay')
    if unit['batch'] != BATCH: raise ValueError('Demo expects a batch-8 plan')
    base_workload = json.loads(Path(cfg['workload_path']).read_text())
    out = a.session / a.side; out.mkdir(parents=True, exist_ok=True); requests = a.session / 'requests'; requests.mkdir(exist_ok=True)
    status = lambda **kw: atomic_json(out / 'status.json', dict(kw, side=a.side, arm=unit['arm'], k=unit['k'], host=os.uname().nodename, time=time.time()))
    status(state='loading')
    import torch
    import flashinfer  # noqa: F401
    import serve.run as native
    from qspec.w4_manifest_versions import install_versioned_loader
    import serve.model.w4_draft as artifact_module
    install_versioned_loader(artifact_module)
    from serve.model.w4_draft import MarlinBackend, load_manifest
    from serve.request.kv_cache_ptr.pillar import PillarCachePtr
    from qspec.real_modes import ModeEngine, REFILL_PER_EVENT
    from qspec.real_workload import grade_completion
    from qspec.w4_preflight import integration_preflight
    from transformers import AutoTokenizer
    snapshot = PROJECT / 'hf_cache/hub' / ('models--' + cfg['model'].replace('/', '--')) / 'snapshots' / cfg['model_revision']
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    if Path(native.__file__).resolve() != Path(cfg['overlay_path']) / 'serve/run.py': raise RuntimeError('Wrong engine overlay')
    manifest = load_manifest(cfg['draft_manifest'], cfg['shape'], (BATCH,)); MarlinBackend(manifest)
    PillarCachePtr.MAX_TOTAL_DRAFT_KV_LEN = cfg['draft_capacity']; PillarCachePtr.MAX_TOTAL_VERIFY_KV_LEN = cfg['verify_capacity']
    problems = [e for e in base_workload['entries'] if e['sample_idx'] == 0]

    def build_entries(req, history):
        """Eight requests per turn. Math: the chosen problem and the 7 after it. Chat: 8 samples of one prompt."""
        if req['mode'] == 'math':
            if req.get('ids'):   # a fixed set, e.g. the demo's "/math easy": problems every measured run solved
                by_id = {e['problem_id']: e for e in problems}
                return [dict(by_id[i]) for i in req['ids']][:BATCH]
            n = int(req['problem']) % len(problems)
            return [dict(problems[(n + i) % len(problems)]) for i in range(BATCH)]
        messages = history + [dict(role='user', content=req['text'])]
        ids = list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=bool(req.get('thinking', True))))
        seed = int(req.get('seed', 20261206))
        return [dict(dataset='chat', problem_id='chat:%s' % req['id'], source_sample_idx=0, source_seed=seed + i, seed=seed + i, sample_idx=0,
                     prompt_token_ids=ids, gold_answer=None, observation_id='chat-%s-%d' % (req['id'], i)) for i in range(BATCH)]

    def run(model, kv_pool, reqs, **kwargs):
        integration_preflight(model, kv_pool, batch=BATCH, k=unit['k'], vocab=cfg['shape']['vocab_size'], seed=20261124,
                              cache_mode='pillar_full_draft' if unit['arm'] == 'w4_full' else unit['mode'])
        history = []; served = 0
        status(state='ready', kv_pages=int(kv_pool.capacity))
        while True:
            path = requests / ('%04d.json' % served)
            while not path.exists(): time.sleep(.02)
            time.sleep(.05); req = json.loads(path.read_text()); served += 1
            if req['mode'] == 'quit':
                # Leave here: the engine's own end-of-run report expects finished benchmark requests.
                status(state='stopped'); sys.stdout.flush(); os._exit(0)
            if req['mode'] == 'reset': history = []; continue
            entries = build_entries(req, history); longest = max(len(e['prompt_token_ids']) for e in entries)
            cap = max(64, min(int(req.get('cap', 4096)), PAGE_LIMIT - longest))
            workload = dict(base_workload, entries=entries, sampling=dict(base_workload['sampling'], max_new_tokens=cap))
            stream = (out / ('turn_%s.jsonl' % req['id'])).open('w')
            emit = lambda row: (stream.write(json.dumps(row) + '\n'), stream.flush())
            emit(dict(event='start', mode=req['mode'], cap=cap, prompt_ids=entries[0]['prompt_token_ids'], time=time.time(),
                      problem=entries[0]['problem_id'], gold=entries[0]['gold_answer']))
            engine = ModeEngine(model, kv_pool, workload, unit['arm'], BATCH, unit['k'], kwargs, 900, timing_only=True, profile_components=False,
                                refill_chunk_per_event=cfg.get('refill_policy') == REFILL_PER_EVENT, **plan['overhead'])
            shown = entries[0]['observation_id']; state = dict(total=0, pending=[], last=0., first=None)
            original = engine.append
            def append(r, ids, rows):
                original(r, ids, rows); ids = [int(t) for t in ids]
                if not ids: return
                now = time.perf_counter(); state['total'] += len(ids)
                if state['first'] is None: state['first'] = now
                if r.real_entry['observation_id'] == shown: state['pending'].extend(ids)
                if now - state['last'] > .05:
                    emit(dict(t=now - engine.started, all=state['total'], ids=state['pending'])); state['pending'] = []; state['last'] = now
            engine.append = append
            status(state='generating', turn=req['id'])
            try:
                completed, tails = engine.run()
                emit(dict(t=engine.elapsed, all=state['total'], ids=state['pending']))
                first = next(r for r in completed if r.real_entry['observation_id'] == shown)
                done = dict(event='done', seconds=engine.elapsed, tokens_all=sum(len(r.real_committed) for r in completed + list(tails)),
                            tokens_shown=len(first.real_committed), finish=first.real_finish, rounds=len(engine.rounds),
                            tokens_per_round=(sum(e['appended'] for e in engine.rounds) / len(engine.rounds)) if engine.rounds else None)
                done['tokens_per_second'] = done['tokens_all'] / done['seconds']
                if req['mode'] == 'math':
                    grades = [grade_completion(r.real_entry, r.real_committed, finish_reason=r.real_finish, tokenizer=tokenizer) for r in completed if r.real_entry['scored']]
                    mine = next(g for g in grades if g['observation_id'] == shown)
                    done.update(correct=bool(mine['correct']), answer=mine['extracted_answer'], correct_all=sum(bool(g['correct']) for g in grades), graded=len(grades))
                else:
                    history += [dict(role='user', content=req['text']),
                                dict(role='assistant', content=strip_thinking(tokenizer.decode(first.real_committed, skip_special_tokens=True)))]
                emit(done)
            except BaseException as exc:
                emit(dict(event='error', error=type(exc).__name__ + ': ' + str(exc))); status(state='failed', error=str(exc)); stream.close(); raise
            # Free the cache pages of the requests still running, so the next turn starts from an empty pool.
            torch.cuda.synchronize()
            for r in list(engine.scheduler.active_requests): r.retire()
            engine.scheduler.active_requests = []; engine.reset_pipeline(); kv_pool.step(); torch.cuda.synchronize()
            stream.close(); del engine
            status(state='ready', kv_free=int(kv_pool.num_free_pages), kv_pages=int(kv_pool.capacity), turns=served)

    native.run_base_scheduler = run; native.run_spec_scheduler = run
    longest = max(len(e['prompt_token_ids']) for e in base_workload['entries'])
    mode = dict(bf16_full='bf16_full', bf16_sparse='bf16_control', w4_sparse='w4', w4_full='w4')[unit['arm']]
    native.run_inference([], model_name=cfg['model'], max_batch_size=BATCH, tp_ranks=1, mem_fraction=cfg['mem_fraction'],
        cuda_graph=True, async_cpu=True, kv_cache=unit['mode'], admit_policy='oracle', batch_policy='naive',
        chunk_size=cfg['prefill_query_cap'] // BATCH, clip_length=longest + 16384 + 2 * (unit['k'] + 1),
        dtype='bfloat16', spec_stride=unit['k'], budget_ratio=cfg['budget'], num_min_budget=cfg['min_budget'],
        temperature=base_workload['sampling']['temperature'], result_dir=None,
        draft_weight_manifest=cfg['draft_manifest'], draft_weight_mode=mode, draft_reserve_bytes=unit['reserve_bytes'])


if __name__ == '__main__': main()
