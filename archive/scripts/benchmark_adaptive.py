"""P6 E3 controller for one adaptive-engine run on a closed-loop trace (one arm = one process = one output)."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT, atomic_json
from qspec.native_models import score_tile_guard
from qspec.real_workload import SAMPLING
from qspec.runio import manifest_revision
from qspec.sparsespec_build import assert_compute_node, build_environment, source_revisions
from qspec.sparsespec_check import fingerprint
from qspec.w4_overlay import digest
from qspec.real_overlay import materialize_real_overlay
from qspec.w4_runplan import budget_for, native_gate
from qspec.w4_manifest_versions import install_versioned_loader
from qspec import w4_draft
from qspec_archive.adaptive import check_trace, controller_settings, graph_banks, make_controller
install_versioned_loader(w4_draft)
SOURCE = Path(__file__).resolve().parents[1]
SOURCES = ['scripts/benchmark_adaptive.py', 'scripts/adaptive_worker.py', 'qspec/adaptive.py', 'qspec/adaptive_engine.py',
           'qspec/adaptive_cache.py', 'qspec/adaptive_roles.py', 'qspec/adaptive_preflight.py', 'qspec/real_modes.py',
           'qspec/real_modes_sampling.py','qspec/fast_warp.py', 'qspec/real_modes_selection.py', 'qspec/real_profile.py', 'qspec/real_trace.py',
           'qspec/real_sampling.py', 'qspec/real_workload.py', 'qspec/real_overlay.py', 'qspec/real_selection.py', 'qspec/spec.py',
           'qspec/grade.py', 'qspec/w4_draft.py', 'qspec/w4_overlay.py', 'qspec/w4_runplan.py', 'qspec/w4_manifest_versions.py',
           'qspec/marlin_reference_v4.py', 'qspec/native_models.py', 'qspec/sparsespec_build.py', 'qspec/sparsespec_check.py',
           'qspec/generation.py', 'qspec/runio.py', 'qspec/overhead_rows.py', 'qspec/overhead_cdf.py',
           'third_party_patches/sparsespec_aligned_w4_impl.patch']
NATIVE_MAX_SELECTED = 6 * 1024


def make_plan(a, out):
    trace = check_trace(json.loads(a.trace.read_text()))
    model = trace['model']
    revision = manifest_revision(model)
    if model != 'Qwen/Qwen3-8B' or trace['model_revision'] != revision:
        raise ValueError('Trace model or revision differs from the pinned 8B target')
    if trace['sampling'] != dict(SAMPLING, temperature=trace['sampling'].get('temperature')) or trace['sampling']['temperature'] not in (.3, .6, 1.):
        raise ValueError('Trace sampling differs from the project sampling')
    cache = PROJECT / 'hf_cache/hub' / ('models--' + model.replace('/', '--'))
    if (cache / 'refs/main').read_text().strip() != revision:
        raise ValueError('Cached model revision differs')
    config = json.loads((cache / 'snapshots' / revision / 'config.json').read_text())
    shape = {key: config[key] for key in ('num_hidden_layers', 'num_key_value_heads', 'num_attention_heads', 'head_dim', 'vocab_size',
                                          'hidden_size', 'intermediate_size', 'max_position_embeddings')}
    controller = json.loads(a.controller.read_text()) if Path(a.controller).is_file() else json.loads(str(a.controller))
    make_controller(controller)
    ks = sorted(set(map(int, a.ks.split(','))))
    levels = sorted(set(map(int, a.levels.split(','))))
    used = controller_settings(controller)
    if any(s.mode != 'off' and s.k not in ks for s in used):
        raise ValueError('Controller proposes a draft length outside the declared bank')
    kmax = max(ks)
    score_tile_guard(shape, ks)
    gates = {}
    for k, path in zip(ks, a.native_gates.split(',')):
        gates[str(k)] = native_gate(Path(path), shape, k, PROJECT)
    if len(gates) != len(ks):
        raise ValueError('One native kernel proof per declared draft length is required, in the order of --ks')
    max_prompt = max(len(e['prompt_token_ids']) for e in trace['entries'])
    max_cap = max(e['cap'] for e in trace['entries'])
    if max_prompt + 16384 + 2 * (kmax + 1) > shape['max_position_embeddings'] or max_cap > 16384:
        raise ValueError('Trace context exceeds the model limit')
    if max(a.min_budget, -(-(max_prompt + max_cap + kmax + 2) * a.budget_ratio // 1)) >= NATIVE_MAX_SELECTED:
        raise ValueError('Sparse token budget would reach the native selected-buffer capacity')
    if max(p['concurrency'] for p in trace['phases']) > a.max_active:
        raise ValueError('Trace concurrency exceeds --max-active')
    overlay, info = materialize_real_overlay(PROJECT, out)
    reserve = int(a.reserve_gib * 1024 ** 3)
    primary = a.manifest.resolve()
    extras = [Path(p).resolve() for p in a.extra_manifests.split(',') if p]
    budget = budget_for(primary, shape, a.max_active, kmax, reserve)
    proof_paths = set()
    for manifest in [primary, *extras]:
        proof_paths.update([manifest, manifest.parent / 'plan.json', manifest.parent / 'summary.json'])
    prefill_cap = 256
    banks = graph_banks(ks, levels, a.max_active, prefill_cap)
    cfg = dict(engine='adaptive_round_switch_v1', model=model, model_revision=revision, shape=shape, sampling=trace['sampling'],
               trace_path=str(a.trace.resolve()), trace_sha256=digest(a.trace), trace_fingerprint=trace['fingerprint'], trace_name=trace['name'],
               controller=controller, ks=ks, levels=levels, kmax=kmax, max_active=a.max_active, banks=banks,
               timing_only=a.timing_only, audit=not a.timing_only, profile_components=a.profile_components,
               mem_fraction=a.mem_fraction, reserve_bytes=reserve, nominal_model_bytes=budget.reserved_model_bytes,
               budget=a.budget_ratio, min_budget=a.min_budget, prefill_query_cap=prefill_cap,
               draft_capacity=512 * 1024, verify_capacity=512 * 1024, arm_seconds=a.arm_seconds,
               source_revisions=source_revisions(PROJECT / 'code/third_party'), native_gates=gates,
               draft_manifest=str(primary), extra_manifests=[str(p) for p in extras],
               marlin_plan_fingerprint=budget.manifest.plan_fingerprint, marlin_proof_files={str(p): digest(p) for p in sorted(proof_paths)},
               overlay_path=str(overlay), overlay_files=info['overlay_files'], overlay_identity=info['identity'],
               stride_note='One process serves every declared draft length: the native kernel templates do not reference the '
                           'compile-time stride constant and the score-kernel tile dispatch is the same for all k+1 <= 12; the worker asserts both.',
               measurement_mode='timing_only' if a.timing_only else 'instrumented')
    plan = dict(config=cfg, units=[dict(name='adaptive')], source_hashes={n: fingerprint((SOURCE / n).read_text()) for n in SOURCES},
                scope='Closed-loop trace, real requests only; wall time from first admission to last completion includes every prefill, '
                      'switch, transitional round, sampling and bookkeeping step.')
    if a.profile_components:
        plan['scope'] += ' COMPONENT PROFILE: diagnostic overhead, not for throughput claims.'
    plan['fingerprint'] = fingerprint(plan)
    return plan


def stop(proc):
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace', type=Path, required=True)
    p.add_argument('--controller', required=True, help='JSON text or file: {"type":"fixed","setting":"sparse:6"} | table | schedule')
    p.add_argument('--ks', default='4,6')
    p.add_argument('--levels', default='4,8,16,32')
    p.add_argument('--max-active', type=int, default=32)
    p.add_argument('--manifest', type=Path, default=PROJECT / 'results/P2/marlin_gate_8b_fp32_v4/marlin_manifest.json')
    p.add_argument('--extra-manifests', default=','.join(str(PROJECT / x) for x in ('results/P4_astra/marlin_8b_b4/marlin_manifest.json', 'results/P6_astra/marlin_b24/marlin_manifest.json')))
    p.add_argument('--native-gates', required=True, help='Comma list of capacity_kernel_gate/result.json, one per --ks entry, same order')
    p.add_argument('--budget-ratio', type=float, default=.2)
    p.add_argument('--min-budget', type=int, default=128)
    p.add_argument('--mem-fraction', type=float, default=.85)
    p.add_argument('--reserve-gib', type=float, default=5.)
    p.add_argument('--arm-seconds', type=int, default=2300)
    p.add_argument('--max-seconds', type=int, default=2800)
    p.add_argument('--timing-only', action='store_true')
    p.add_argument('--profile-components', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with (out / '.adaptive.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = make_plan(a, out)
        path = out / 'plan.json'
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError('Changed adaptive plan/sources; use a fresh output')
        atomic_json(path, plan)
        if a.dry_run:
            print(json.dumps(dict(status='dry_run_gates_valid', fingerprint=plan['fingerprint'], banks=plan['config']['banks'])))
            return
        target = out / 'adaptive'
        if (target / 'result.json').exists():
            (out / 'DONE').write_text('Adaptive arm complete.\n')
            return
        assert_compute_node()
        env = build_environment(PROJECT, PROJECT / 'build_cache/sparsespec/native')
        env.update(PYTHONPATH=os.pathsep.join([plan['config']['overlay_path'], str(SOURCE), env['PYTHONPATH']]),
                   LOCAL_RANK='0', LOCAL_WORLD_SIZE='1', PYTHONOPTIMIZE='0', VLLM_MARLIN_USE_ATOMIC_ADD='0', CUDA_LAUNCH_BLOCKING='0')
        env.pop('VLLM_MARLIN_INPUT_DTYPE', None)
        def interrupted(*ignored):
            raise KeyboardInterrupt()
        signal.signal(signal.SIGINT, interrupted)
        signal.signal(signal.SIGTERM, interrupted)
        if target.exists():
            # A previous instance was interrupted: nothing partial is reusable.
            stale = out / 'interrupted' / str(time.time_ns())
            stale.parent.mkdir(exist_ok=True)
            target.rename(stale)
        target.mkdir()
        remaining = a.max_seconds - (time.monotonic() - started) - 15
        with (target / 'worker.log').open('a') as log:
            proc = subprocess.Popen([str(PROJECT / 'code/envs/sparsespec/.venv/bin/python'), str(SOURCE / 'scripts/adaptive_worker.py'),
                                     '--plan', str(path), '--out', str(target)], env=env, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                code = proc.wait(timeout=remaining)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                stop(proc)
                atomic_json(out / 'PAUSED.json', dict(reason='Allocation turnover; the whole arm reruns'))
                return
            except BaseException:
                stop(proc)
                raise
        if code:
            atomic_json(out / 'FAILED.json', dict(returncode=code, log=str(target / 'worker.log')))
            raise RuntimeError('Adaptive arm failed; partial observations are diagnostic only')
        (out / 'DONE').write_text('Adaptive arm complete.\n')
        print(json.dumps(dict(status='complete')))


if __name__ == '__main__':
    main()
