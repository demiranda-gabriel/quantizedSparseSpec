"""Rebuild the integrated timing report from complete four-arm cohorts and the live audit."""
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from compare_overhead_records import compare
from summarize_astra_trials import RESULTS, phase_ms

ROOT = RESULTS / 'P3_astra'
ARMS = ('bf16_full', 'bf16_sparse', 'w4_sparse', 'w4_full')
SETTINGS = ((4096, 8, 1), (4096, 8, 2), (4096, 16, 1), (4096, 16, 2), (8192, 8, 1))
RESTART = datetime(2026, 11, 25, 20, 23, tzinfo=timezone.utc).timestamp()
REMEASURED = {(4096, 8, 2): ARMS[1:], (4096, 16, 2): ARMS[2:], (8192, 8, 1): ('w4_full',)}


def read(path):
    return json.loads(path.read_text())


def source_root(cap, batch, repeat, arm):
    suffix = '_postrestart' if arm in REMEASURED.get((cap, batch, repeat), ()) else ''
    return ROOT / f'integrated_{cap}_b{batch}_r{repeat}{suffix}'


def checked_plan(root, cap, expected_arms, require_complete):
    plan = read(root/'plan.json')
    config = plan['config']
    fingerprint = hashlib.sha256(json.dumps({key: val for key, val in plan.items() if key != 'fingerprint'},
                                             sort_keys=True).encode()).hexdigest()
    if (require_complete and (not (root/'DONE').is_file() or read(root/'real_summary.json')['status'] != 'complete')
            or fingerprint != plan['fingerprint'] or tuple(config['arms']) != expected_arms
            or not config['timing_only'] or config['profile_components'] or config['cuda_launch_blocking']
            or config['diagnostic_cap'] != cap or config['k'] != 4 or config['budget'] != .05
            or config['min_budget'] != 128 or plan['overhead'] != dict(stage_rows=True, parallel_cdf=True, fold_stall=True)):
        raise ValueError(f'Incomplete or mismatched timing plan: {root}')
    return plan


def rows_for(cap, batch, repeat):
    rates = {}
    reference = None
    replacements = REMEASURED.get((cap, batch, repeat), ())
    for arm in ARMS:
        root = source_root(cap, batch, repeat, arm)
        fresh = arm in replacements
        plan = checked_plan(root, cap, replacements if fresh else ARMS, fresh or not replacements)
        config, fingerprint = plan['config'], plan['fingerprint']
        unit = root / f'b{batch}_{arm}'
        if ((unit/'result.json').stat().st_mtime >= RESTART) != fresh:
            raise ValueError(f'Unexpected result time relative to HQ restart: {unit}')
        result = read(unit/'result.json')
        identity = [result[key] for key in ('kv_capacity', 'charged_resources', 'gpu_total_bytes',
                                            'target_weight_content_fingerprint')]
        if reference is None:
            reference = identity
        if (result['status'] != 'measured' or result['fingerprint'] != fingerprint or result['configuration'] != config
                or result['unit'] not in plan['units'] or result['unit']['arm'] != arm or result['unit']['batch'] != batch
                or result['completed_scored'] != 60 or identity != reference or not result['target_weights_unchanged']
                or result['integration_gate']['status'] != 'PASS' or not result['capacity_check']['sufficient']
                or result['trace_rows'] or result['q_sentinel']['status'] != 'disabled'):
            raise ValueError(f'Mismatched timing arm: {unit}')
        packed = 4 * config['shape']['num_hidden_layers'] if arm.startswith('w4_') else 0
        if result['q_sentinel']['packed_module_counts'] != dict(target=0, draft=packed):
            raise ValueError(f'Incorrect weight role: {unit}')
        if arm == 'w4_full' and (result['draft_attention']['draft_attention'] != 'full_kv_indices'
                                 or result['selection_checks'] != 0):
            raise ValueError(f'Incorrect full draft attention: {unit}')
        phases = phase_ms(unit)
        expected = {'prefill', 'normal'} if arm == 'bf16_full' else {'prefill', 'draft', 'verify', 'stall'}
        if set(phases) != expected:
            raise ValueError(f'Unexpected phase ledger: {unit}')
        tps = result['output_tokens'] / result['seconds']
        if not math.isclose(tps, result['output_tokens_per_second'], rel_tol=1e-12):
            raise ValueError(f'Inconsistent throughput: {unit}')
        rates[arm] = tps
        phase_cells = [f'{phases[key]:.3f}' if key in phases else '—' for key in ('normal','draft','verify','stall')]
        committed = result['E_R']
        if arm != 'bf16_full':
            with (unit/'rounds.jsonl').open() as stream:
                appended = sum(json.loads(line)['appended'] for line in stream)
            if not math.isclose(committed, appended/result['round_count'], rel_tol=1e-12):
                raise ValueError(f'Inconsistent per-round yield: {unit}')
        yield ([str(cap), str(batch), str(repeat), arm, f'{tps:.2f}', f'{tps/rates["bf16_full"]:.4f}',
                '—' if committed is None else f'{committed:.4f}', *phase_cells],
               (config['workload_fingerprint'], plan['source_hashes'], config['model_revision'], reference))


def main():
    lines = ['# Qwen3-8B integrated four-arm benchmark', '',
        'All-slot output tokens/s include scored and filler requests. Each ratio uses the BF16 full base from the same cap, batch and repeat. E[R] counts committed tokens per request-round. The workload is 30 math problems × two seeds, temperature 0.6 and k=4. All arms ran timing-only with staged sampling inputs, the parallel post-nucleus CDF and the folded VERIFY completion enabled.', '',
        '| Cap | Batch | Run | Arm | tok/s | vs base | E[R] | Base step ms | Draft step ms | Verify ms | Bookkeeping ms |',
        '|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    identity = None
    ratios = defaultdict(list)
    for setting in SETTINGS:
        for cells, current in rows_for(*setting):
            if identity is None:
                identity = current
            if current != identity:
                raise ValueError('Source, workload, target or resource identity differs across runs')
            lines.append('| ' + ' | '.join(cells) + ' |')
            ratios[(*setting[:2], cells[3])].append(float(cells[5]))
    lines.extend(['', '### W4 comparison', ''])
    for cap, batch in dict.fromkeys(setting[:2] for setting in SETTINGS):
        labels = []
        for arm in ('w4_sparse', 'w4_full'):
            values = ratios[cap, batch, arm]
            span = (f'{min(values):.3f}–{max(values):.3f}' if len(values) > 1 else f'{values[0]:.3f}')
            labels.append(f'`{arm}` {span}×')
        lines.append(f'- At cap {cap} and batch {batch}, the speedups were ' + ' and '.join(labels) + ' versus the matched base.')
    lines.extend(['', 'Phase times are arithmetic means of the host wall intervals in each arm’s iteration ledger. A dash marks an inapplicable phase. Prefill/refill contribute to throughput and are excluded from the steady-step columns. In the optimized asynchronous loop the logical bookkeeping phase includes time waiting for outstanding VERIFY GPU work. The full steady round takes 4 × draft + verify + bookkeeping.', '',
        'The W4 full-attention arm uses packed draft weights and native tag-0 full-context attention. It skips sparse selection and the VERIFY score rematerialization that feeds selection. Every timing arm completed all 60 scored observations, passed its integration and target-weight checks and used matched charged resources. Cap 8192 was measured once at batch 8. Batch 16 at that cap exceeds the matched KV capacity.', '',
        '## Fixed-input oracle', '',
        '| Batch | Logit rows | Accepted proposals | Corrections | Bonuses | Request-rounds |',
        '|---:|---:|---:|---:|---:|---:|'])
    for batch in (8, 16):
        unit = ROOT / 'integrated_oracle_w4full' / f'b{batch}_w4_full'
        oracle, result = read(unit/'audit.json'), read(unit/'result.json')
        if (oracle['status'] != 'PASS' or oracle['plan'] != result['fingerprint'] or oracle['observations'] != 60
                or result['unit']['arm'] != 'w4_full' or result['draft_attention']['draft_attention'] != 'full_kv_indices'
                or result['selection_checks'] != 0 or oracle['request_rounds'] != result['round_count']
                or oracle['corrections'] + oracle['bonuses'] != result['round_count']):
            raise ValueError(f'Incomplete W4 full oracle: {unit}')
        lines.append('| ' + ' | '.join(map(str, [batch, *(oracle[key] for key in
            ('logit_rows','accepted_proposals','corrections','bonuses','request_rounds'))])) + ' |')
    lines.extend(['', 'The cap64 oracle compares optimized and original samplers on identical live inputs with independent seeded RNG streams, including the actual gathered q/proposals, corrections and bonuses. Its timing is excluded. This checks incremental sampler parity. The existing independent sparse trajectory and dense-reference gates retain their prior results.', '',
        'At cap 4096 the following independent W4 full-attention comparisons use all scored completion IDs and per-request rejection/rollback ledgers.', '',
        '| Batch | Reference | Candidate | Identical completions / 60 | Identical round ledgers / 60 |',
        '|---:|---|---|---:|---:|'])
    for batch in (8, 16):
        unit = f'b{batch}_w4_full'
        first = source_root(4096, batch, 1, 'w4_full')/unit
        second = source_root(4096, batch, 2, 'w4_full')/unit
        original = RESULTS/'P3'/f'real_8b_4arm_cap4096_timing_b{batch}_r1'/unit
        pairs = [('integrated run 1', 'integrated run 2', first, second)]
        if (original/'result.json').exists():
            pairs.insert(0, ('unoptimized', 'integrated run 1', original, first))
        for reference, candidate, source, dest in pairs:
            replay = compare(source, dest)
            lines.append(f'| {batch} | {reference} | {candidate} | {replay["identical_completions"]} | {replay["identical_round_ledgers"]} |')
    lines.extend(['',
        '## HQ restart exclusions', '',
        'The HQ server restarted at 20:23 UTC on November 25. Three original controllers retained their locks while HQ started replacement instances. Only units already complete before 20:23 were retained from the original roots. After the orphan locks cleared at 20:37 UTC, six timings were measured in fresh `_postrestart` roots. Their original pre-restart BF16 full measurements supply the matched denominators.', '',
        '| Cap | Batch | Repeat | Running at restart | Remeasured arms | HQ job |',
        '|---:|---:|---:|---|---|---:|',
        '| 4096 | 8 | 2 | bf16_sparse | bf16_sparse, w4_sparse, w4_full | 7708 |',
        '| 4096 | 16 | 2 | w4_sparse | w4_sparse, w4_full | 7709 |',
        '| 8192 | 8 | 1 | w4_full | w4_full | 7710 |', '',
        'The runs used merge commit `1565629` on `astra/overhead`. Each `results/P3_astra/integrated_<cap>_b<batch>_r<run>/` directory contains its plan, result, rounds and iteration ledgers. Rebuild with `python3 code_astra/scripts/report_integrated_8b.py` from `final_project`.', '',
        'The comma-list option was `--arms bf16_full,bf16_sparse,w4_sparse,w4_full`. Omitting it selects the original three. Timing runs used `--stage-rows --parallel-cdf --fold-stall --timing-only`, budget fraction 0.05 and minimum 128. Repeat numbers identify separate executions with the same canonical arm order. Each completed arm is a checkpoint. An allocation resume can use a different physical A100.'])
    (ROOT/'integrated_report.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
