"""GPU-only P6 adaptive-engine arm: one closed-loop trace, one controller."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT, atomic_json
from qspec.sparsespec_build import assert_compute_node, assert_cuda_major, source_revisions
from qspec.sparsespec_check import fingerprint
from qspec.w4_overlay import digest
from qspec.w4_runplan import native_gate
from qspec_archive.adaptive import check_trace, make_controller, summarize_trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    assert_compute_node()
    plan = json.loads(a.plan.read_text())
    cfg = plan['config']
    if fingerprint({k: v for k, v in plan.items() if k != 'fingerprint'}) != plan['fingerprint']:
        raise ValueError('Corrupt adaptive plan')
    for name, sha in plan['source_hashes'].items():
        if fingerprint((Path(__file__).resolve().parents[1] / name).read_text()) != sha:
            raise ValueError('Changed adaptive source:' + name)
    for name, sha in cfg['overlay_files'].items():
        if digest(Path(cfg['overlay_path']) / name) != sha:
            raise ValueError('Changed source overlay')
    for path, sha in cfg['marlin_proof_files'].items():
        if digest(path) != sha:
            raise ValueError('Changed Marlin proof')
    for k, gate in cfg['native_gates'].items():
        if native_gate(gate['path'], cfg['shape'], int(k), PROJECT) != gate:
            raise ValueError('Changed native proof')
    if source_revisions(PROJECT / 'code/third_party') != cfg['source_revisions']:
        raise ValueError('Changed native revisions')
    if digest(cfg['trace_path']) != cfg['trace_sha256']:
        raise ValueError('Changed trace')
    trace = check_trace(json.loads(Path(cfg['trace_path']).read_text()))
    controller = make_controller(cfg['controller'])
    import torch
    import flashinfer
    assert_cuda_major(torch.version.cuda, Path(os.environ['CUDA_HOME']))
    if not __debug__ or torch.cuda.get_device_capability() != (8, 0):
        raise RuntimeError('Adaptive arm requires assertions and SM80')
    if not Path(flashinfer.__file__).resolve().is_relative_to(PROJECT / 'code/third_party/flashinfer-ai'):
        raise RuntimeError('Wrong FlashInfer build')
    import serve.run as native
    from qspec.w4_manifest_versions import install_versioned_loader
    import serve.model.w4_draft as artifact_module
    install_versioned_loader(artifact_module)
    from serve.model.w4_draft import MarlinBackend, PackedDraftLinear, assert_target_unchanged, load_manifest
    from serve.request.kv_cache_ptr.pillar import PillarCachePtr
    from serve.request.request import Request
    from serve.attention.backend import BatchTopKAttention
    from qspec_archive.adaptive_cache import AttentionState, install_adaptive_attention
    from qspec_archive.adaptive_roles import make_factory
    from qspec_archive.adaptive_engine import AdaptiveEngine
    from qspec_archive.adaptive_preflight import adaptive_preflight
    if Path(native.__file__).resolve() != Path(cfg['overlay_path']) / 'serve/run.py':
        raise RuntimeError('Wrong native overlay')
    # One compiled kernel family serves every declared draft length (see plan stride_note).
    gqa = cfg['shape']['num_attention_heads'] // cfg['shape']['num_key_value_heads']
    if 'MAX_SPEC_STRIDE' in BatchTopKAttention.core_variant_decl + BatchTopKAttention.score_variant_decl or gqa * (cfg['kmax'] + 1) > 48:
        raise RuntimeError('Native kernels depend on the compiled stride; a per-length process is required')
    state = AttentionState()
    attention, _ = install_adaptive_attention(PillarCachePtr, Request, state)
    built = {}
    artifact_module.make_aligned_w4_dispatcher = make_factory(artifact_module, state, cfg['banks'], cfg['extra_manifests'], built)
    manifest = load_manifest(cfg['draft_manifest'], cfg['shape'], (cfg['max_active'],))
    if manifest.plan_fingerprint != cfg['marlin_plan_fingerprint']:
        raise ValueError('Changed Marlin manifest')
    MarlinBackend(manifest)
    PillarCachePtr.MAX_TOTAL_DRAFT_KV_LEN = cfg['draft_capacity']
    PillarCachePtr.MAX_TOTAL_VERIFY_KV_LEN = cfg['verify_capacity']
    holder = {}

    def run(model, kv_pool, reqs, **kwargs):
        holder['model'] = model
        if model.budget.reserved_model_bytes != cfg['nominal_model_bytes']:
            raise RuntimeError('Matched pool charge differs')
        target_count = sum(isinstance(m, PackedDraftLinear) for m in model.target.model.modules())
        draft_count = sum(isinstance(m, PackedDraftLinear) for m in model.draft.model.modules())
        if target_count or draft_count != 4 * cfg['shape']['num_hidden_layers']:
            raise RuntimeError('Actual packed module role count failed')
        if kv_pool.kv_cache_class is not PillarCachePtr:
            raise RuntimeError('Unexpected native cache class')
        holder['packed_module_counts'] = dict(target=target_count, draft=draft_count)
        cases = sorted({(cfg['max_active'], cfg['kmax']), (min(cfg['levels']), min(cfg['ks']))})
        holder['gate'] = adaptive_preflight(model, kv_pool, state, cases=cases, vocab=cfg['shape']['vocab_size'], seed=20261128)
        engine = AdaptiveEngine(model, kv_pool, trace, controller, state, kwargs, cfg['arm_seconds'], kmax=cfg['kmax'],
                                max_active=cfg['max_active'], timing_only=cfg['timing_only'],
                                profile_components=cfg['profile_components'], audit=cfg['audit'])
        holder['engine'] = engine
        engine.run()
        return engine.completed

    native.run_base_scheduler = run
    native.run_spec_scheduler = run

    def timeout(*ignored):
        raise TimeoutError('Allocation interruption; partial arm cannot publish metrics')
    signal.signal(signal.SIGTERM, timeout)
    signal.signal(signal.SIGINT, timeout)
    a.out.mkdir(parents=True, exist_ok=True)
    primary_error = None
    max_prompt = max(len(e['prompt_token_ids']) for e in trace['entries'])
    try:
        native.run_inference([], model_name=cfg['model'], max_batch_size=cfg['max_active'], tp_ranks=1, mem_fraction=cfg['mem_fraction'],
                             cuda_graph=True, async_cpu=True, kv_cache='pillar', admit_policy='oracle', batch_policy='naive',
                             chunk_size=cfg['prefill_query_cap'] // cfg['max_active'], clip_length=max_prompt + 16384 + 2 * (cfg['kmax'] + 1),
                             dtype='bfloat16', spec_stride=cfg['kmax'], budget_ratio=cfg['budget'], num_min_budget=cfg['min_budget'],
                             temperature=trace['sampling']['temperature'], result_dir=None, draft_weight_manifest=cfg['draft_manifest'],
                             draft_weight_mode='w4', draft_reserve_bytes=cfg['reserve_bytes'])
    except BaseException as exc:
        primary_error = exc
        engine = holder.get('engine')
        atomic_json(a.out / 'failure_diagnostics.json', dict(error_type=type(exc).__name__, error=str(exc),
            completed_requests=len(engine.completed) if engine else 0, boundaries=engine.boundaries[-8:] if engine else [],
            plan=engine.plan.realized.label if engine and engine.plan else None,
            last_selection_events=engine.selection_trace if engine else [], last_iterations=engine.iterations[-16:] if engine else []))
        raise
    finally:
        if holder.get('model') is not None:
            try:
                assert_target_unchanged(holder['model'].target.model, holder['model'].target_weight_snapshot, True)
            except BaseException as audit_error:
                if primary_error is None:
                    raise
                atomic_json(a.out / 'target_audit_after_failure.json', dict(status='not_certified', error=str(audit_error), primary_error=str(primary_error)))
    engine = holder['engine']
    model = holder['model']
    write_outputs(a.out, plan, trace, engine, model, holder, built, attention, torch, flashinfer)


def write_outputs(out, plan, trace, engine, model, holder, built, attention, torch, flashinfer):
    cfg = plan['config']
    from qspec.real_workload import grade_completion
    from transformers import AutoTokenizer
    snapshot = PROJECT / 'hf_cache/hub' / ('models--' + cfg['model'].replace('/', '--')) / 'snapshots' / cfg['model_revision']
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    records = []
    token_digest = hashlib.sha256()
    for r in sorted(engine.completed, key=lambda r: r.real_entry['order']):
        entry = {k: v for k, v in r.real_entry.items() if k != 'prompt_token_ids'}
        record = dict(entry=entry, prompt_tokens=len(r.real_entry['prompt_token_ids']), output_ids=r.real_committed, finish_reason=r.real_finish,
                      admitted_at=r.real_admitted_at, finished_at=r.real_finished_at, rounds=len(r.real_rounds))
        if 'gold_answer' in r.real_entry:
            record['grade'] = grade_completion(r.real_entry, r.real_committed, finish_reason=r.real_finish, tokenizer=tokenizer)
        token_digest.update(json.dumps([entry['observation_id'], r.real_committed, r.real_finish], sort_keys=True, separators=(',', ':')).encode() + b'\n')
        records.append(record)
    (out / 'records.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    (out / 'rounds.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in engine.rounds))
    (out / 'iterations.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in engine.iterations))
    (out / 'boundaries.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in engine.boundaries))
    summary = summarize_trace([dict(tokens=len(r['output_ids']), finish=r['finish_reason'], admitted=r['admitted_at'], finished=r['finished_at']) for r in records],
                              engine.boundaries, engine.elapsed)
    if summary['requests'] != len(trace['entries']):
        raise RuntimeError('Incomplete trace cannot publish metrics')
    rounds = engine.rounds
    by_setting = {}
    for event in rounds:
        row = by_setting.setdefault(event['setting'], dict(request_rounds=0, appended=0, proposed=0, accepted=0))
        row['request_rounds'] += 1
        row['appended'] += event['appended']
        row['proposed'] += event['proposed']
        row['accepted'] += event['accepted']
    for row in by_setting.values():
        row['E_R'] = row['appended'] / row['request_rounds']
        row['proposal_acceptance'] = row['accepted'] / row['proposed']
    grades = [r['grade'] for r in records if 'grade' in r]
    budget = model.budget
    result = dict(status='measured', **summary, rounds_by_setting=by_setting, round_count=len(rounds),
                  E_R=sum(e['appended'] for e in rounds) / len(rounds) if rounds else None,
                  accuracy=dict(correct=sum(g['correct'] for g in grades), total=len(grades)) if grades else None,
                  token_digest=token_digest.hexdigest(), records_sha256=digest(out / 'records.jsonl'),
                  unit=plan['units'][0], configuration=cfg, fingerprint=plan['fingerprint'], integration_gate=holder['gate'],
                  q_sentinel=dict(status='disabled' if cfg['timing_only'] else 'PASS', checked_request_rounds=engine.sampler.sentinel_rounds,
                                  packed_module_counts=holder['packed_module_counts']),
                  random_stream_audit='PASS' if cfg['audit'] else 'disabled',
                  target_weights_unchanged=True,
                  target_weight_content_fingerprint=fingerprint({n: v[-1] for n, v in model.target_weight_snapshot['parameters'].items()}),
                  role_graph_banks=model.role_banks, built=built, attention=attention, kv_capacity=int(engine.kv_pool.capacity),
                  gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
                  charged_resources=dict(target_bytes=budget.target_bytes, packed_bytes=budget.packed_bytes, reserve_bytes=budget.reserve_bytes, total=budget.reserved_model_bytes),
                  peak_cuda_bytes=torch.cuda.max_memory_allocated(), torch=torch.__version__, cuda=torch.version.cuda, flashinfer=flashinfer.__version__,
                  graph_tokens=dict(target=dict(total=int(model.target.num_total_tokens), captured=int(model.target.num_captured_tokens), padded=int(model.target.num_padded_tokens)),
                                    draft=dict(total=int(model.draft.num_total_tokens), captured=int(model.draft.num_captured_tokens), padded=int(model.draft.num_padded_tokens))),
                  selection_checks=engine.selection_checks, measurement_mode=cfg['measurement_mode'], profile_components=cfg['profile_components'],
                  timing_policy='Model setup, graph capture and preflight excluded; every prefill, switch, transitional round, sampling, rejection and bookkeeping step included.',
                  throughput_evidence='diagnostic_profile_only' if cfg['profile_components'] else ('timing' if cfg['timing_only'] else 'instrumented'))
    if not cfg['timing_only'] and engine.sampler.sentinel_rounds != len(rounds):
        raise RuntimeError('Missing actual-q sentinel rounds')
    atomic_json(out / 'profile.json', engine.profile_summary)
    atomic_json(out / 'result.json', result)


if __name__ == '__main__':
    main()
