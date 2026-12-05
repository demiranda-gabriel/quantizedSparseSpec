"""Validation companion for an adaptive-engine run: capture every rejection round, every target-only
step and a held-state NORMAL comparison at every VERIFY inside a window of round boundaries.

The window is chosen to straddle setting switches. Outside throughput measurements.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))
from qspec.generation import PROJECT, atomic_json
from qspec.w4_overlay import digest


class TraceDone(Exception):
    pass


def run_child(plan, out, start, count, held):
    import numpy as np
    import torch
    from qspec_archive.adaptive_engine import AdaptiveEngine
    from qspec_archive import path_conditioned as audit
    from scripts import adaptive_worker
    original_run = AdaptiveEngine.run

    def traced_run(engine):
        sampler = engine.sampler
        verify = sampler.verify
        draw = sampler._draw
        step = engine.step
        inside = lambda: start <= engine.boundary_index < start + count
        trace = []
        draws = {}
        offs = []
        diagnostic = None
        if held:
            audit_root = out / 'held_state'
            audit_root.mkdir(exist_ok=True)
            audit_plan = dict(fingerprint=digest(plan), strata=dict(quotas=[count], cuts=[]), journal_steps=1, storage_bytes=19_000_000_000,
                              state_capacity=max(e['cap'] for e in engine.pool.entries) + 8192, arm='adaptive',
                              scope='Live held target KV at every VERIFY in the window; matched-width and single-token NORMAL comparisons',
                              storage='First KV state and every sampled raw and warped target row retained')
            atomic_json(audit_root / 'plan.json', audit_plan)
            diagnostic = audit.LiveDiagnostic(audit_plan, audit_root, 0)
            original_finish = engine.finish_iteration
            checked_step = audit.instrumented_step(type(engine).step)
            engine._diag_selected = False

            def finish(scheduler, active, row, entered, metadata, ids, probs):
                result = original_finish(scheduler, active, row, entered, metadata, ids, probs)
                if engine._diag_selected and row['phase'] == 'verify':
                    engine._diag_verify_ordinal = len(trace)
                    before = len(diagnostic.cases)
                    diagnostic.check(engine)
                    if len(diagnostic.cases) != before + 1:
                        raise ValueError('Held-state case was not recorded')
                    engine._diag_selected = False
                    engine._diag_raw = None
                    engine._diag_inputs = None
                return result
            engine.finish_iteration = finish

        def trace_draw(req, label, n):
            u = draw(req, label, n)
            if inside():
                draws.setdefault(req.real_entry['observation_id'], {}).setdefault(label, []).extend(u.tolist())
            return u
        sampler._draw = trace_draw

        def support(x):
            vals, ids = x.topk(20, dim=-1)
            if not torch.equal((x != 0).sum(-1), (vals != 0).sum(-1)):
                raise ValueError('Support wider than 20')
            ids = ids.masked_fill(vals == 0, x.shape[-1])
            ids, order = ids.sort(-1)
            return ids.cpu().numpy().astype(np.int32), vals.gather(-1, order).cpu().numpy()

        def trace_step(scheduler, prefill=False):
            active = list(scheduler.active_requests)
            role = active[0].status.name if active else None
            if scheduler is engine.scheduler and not prefill and inside():
                if role == 'NORMAL':
                    newly = step(scheduler, prefill)
                    # One ordinary target-only step: the forward just launched sampled one token per active row.
                    torch.cuda.synchronize()
                    n = len(active)
                    ti, tv = support(engine.last_probs[:n])
                    index = len(offs)
                    np.savez_compressed(out / f'off{index:04}.npz', ti=ti, tv=tv, tokens=engine.last_ids[:n].cpu().numpy())
                    offs.append(dict(step=index, boundary=engine.boundary_index, requests=[r.real_entry['observation_id'] for r in active],
                                     uniforms=[draws[r.real_entry['observation_id']]['target'][-1] for r in active]))
                    return newly
                if held and role == 'VERIFY':
                    engine._diag_selected = True
                    return checked_step(engine, scheduler, prefill)
            return step(scheduler, prefill)

        def trace_verify(proposals, q, p, accept, correction, **kw):
            answer = verify(proposals, q, p, accept, correction, **kw)
            if not inside():
                return answer
            requests = [r for r in sampler.scheduler.active_requests if r.status.name == 'STALL']
            k = proposals.shape[1]
            qi, qv = support(q)
            pi, pv = support(p)
            bi, bv = support(engine.last_probs[:len(proposals) * (k + 1)].reshape(len(proposals), k + 1, -1)[:, -1])
            data = dict(bi=bi, bv=bv, qi=qi, qv=qv, pi=pi, pv=pv, proposals=proposals.cpu().numpy(), accept=accept.cpu().numpy(),
                        correction=correction.cpu().numpy(), bonus=kw['bonus_tokens'].cpu().numpy(),
                        reject=answer.first_reject.cpu().numpy(), outputs=answer.outputs.cpu().numpy())
            for slot, r in enumerate(requests):
                data[f'prefix{slot}'] = np.asarray(r.real_committed, dtype=np.int32)
            index = len(trace)
            np.savez_compressed(out / f'round{index:03}.npz', **data)
            trace.append(dict(round=index, boundary=engine.boundary_index, setting=engine.plan.realized.label, proposed=engine.plan.proposed.label,
                              transitional=engine.plan.transitional, k=k, requests=[r.real_entry['observation_id'] for r in requests],
                              seeds=[r.real_entry['seed'] for r in requests],
                              draws={r.real_entry['observation_id']: draws.pop(r.real_entry['observation_id']) for r in requests}))
            return answer
        sampler.verify = trace_verify
        engine.step = trace_step
        original_check = engine.check_boundary

        def check_boundary(plan_):
            original_check(plan_)
            if engine.boundary_index >= start + count - 1:
                torch.cuda.synchronize()
                atomic_json(out / 'draws.json', trace)
                atomic_json(out / 'off_steps.json', offs)
                atomic_json(out / 'window_boundaries.json', engine.boundaries[start:])
                if diagnostic is not None:
                    diagnostic.close()
                raise TraceDone()
        engine.check_boundary = check_boundary
        return original_run(engine)

    AdaptiveEngine.run = traced_run
    sys.argv = [str(adaptive_worker.__file__), '--plan', str(plan), '--out', str(out / 'engine')]
    try:
        adaptive_worker.main()
    except TraceDone:
        if (out / 'engine/target_audit_after_failure.json').exists():
            raise ValueError('Target-byte check failed after deliberate stop')
        atomic_json(out / 'trace_result.json', dict(start_boundary=start, boundaries=count, producer_plan=str(plan), producer_digest=digest(plan),
                                                    held_state=held, diagnostic_digest=digest(__file__), status='diagnostic_complete'))
        (out / 'TRACE_COMPLETE').touch()
    else:
        raise ValueError('Trace ended before the requested window')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--start-boundary', type=int, default=0)
    p.add_argument('--boundaries', type=int, default=24)
    p.add_argument('--held-state', action='store_true')
    p.add_argument('--child', action='store_true')
    a = p.parse_args()
    from qspec.sparsespec_build import assert_compute_node, build_environment
    assert_compute_node()
    out = a.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if (out / 'TRACE_COMPLETE').exists():
        return
    plan = a.source.resolve() / 'plan.json'
    cfg = json.loads(plan.read_text())['config']
    if a.child:
        run_child(plan, out, a.start_boundary, a.boundaries, a.held_state)
        return
    for stale in [out / 'held_state', out / 'engine', *out.glob('round*.npz'), *out.glob('off*.npz')]:
        if stale.exists():
            archive = out / 'interrupted_attempts'
            archive.mkdir(exist_ok=True)
            stale.rename(archive / f'{stale.name}.{os.getpid()}')
    env = build_environment(PROJECT, PROJECT / 'build_cache/sparsespec/native')
    env.update(PYTHONPATH=os.pathsep.join([cfg['overlay_path'], str(SOURCE), env['PYTHONPATH']]), LOCAL_RANK='0', LOCAL_WORLD_SIZE='1',
               PYTHONOPTIMIZE='0', VLLM_MARLIN_USE_ATOMIC_ADD='0', CUDA_LAUNCH_BLOCKING='0')
    env.pop('VLLM_MARLIN_INPUT_DTYPE', None)
    with (out / 'worker.log').open('a') as log:
        subprocess.run([str(PROJECT / 'code/envs/sparsespec/.venv/bin/python'), str(Path(__file__).resolve()), '--source', str(a.source.resolve()),
                        '--out', str(out), '--start-boundary', str(a.start_boundary), '--boundaries', str(a.boundaries), '--child']
                       + (['--held-state'] if a.held_state else []), env=env, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=2600)


if __name__ == '__main__':
    main()
