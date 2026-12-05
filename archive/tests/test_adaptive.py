"""CPU tests for P6 adaptive planning: settings, switch state machine, controllers, banks, closed-loop admission."""
import array
import pytest
from qspec_archive.adaptive import (ClosedLoopAdmission, FixedController, ScheduleController, Setting, SwitchState, TableController,
                            build_trace, check_trace, controller_settings, graph_banks, make_controller, padded_rows,
                            parse_setting, summarize_trace)
from qspec_archive.adaptive_cache import AdaptiveCacheError, AttentionState, install_adaptive_attention, reset_full_context


def test_settings_parse_and_reject_unproven_lengths():
    assert parse_setting('off') == Setting('off')
    assert parse_setting('sparse:6') == Setting('sparse', 6) and parse_setting('full:4').label == 'full:4'
    for bad in ('sparse', 'full:9', 'dense:4', 'off:4'):
        with pytest.raises(ValueError):
            parse_setting(bad)
    with pytest.raises(ValueError):
        Setting('off', 4)


def test_switch_to_sparse_needs_one_transitional_full_round():
    s = SwitchState()
    first = s.plan('sparse:6')
    assert first.transitional and first.mode == 'full' and first.draft_full and first.verify_scores and first.select_sparse
    s.commit(first)
    second = s.plan('sparse:4')
    assert not second.transitional and second.mode == 'sparse' and not second.draft_full and second.verify_scores and second.k == 4
    s.commit(second)
    off = s.plan('off')
    assert off.mode == 'off' and not off.verify_scores and not off.select_sparse
    assert s.commit(off) is True and not s.selection_ready
    again = s.plan('sparse:4')
    assert again.transitional
    s.commit(again)
    full = s.plan('full:6')
    assert full.mode == 'full' and full.draft_full and not full.verify_scores and not full.select_sparse and not full.transitional
    s.commit(full)
    assert s.plan('sparse:6').transitional


def test_every_direction_is_reachable_and_counted():
    s = SwitchState()
    changes = 0
    sequence = ['off', 'full:4', 'sparse:4', 'sparse:4', 'off', 'sparse:6', 'sparse:6', 'full:6', 'off', 'full:6', 'sparse:6', 'sparse:6', 'full:4']
    realized = []
    for item in sequence:
        plan = s.plan(item)
        changes += s.commit(plan)
        realized.append(plan.realized.label)
    pairs = set(zip(realized, realized[1:]))
    modes = {(a.split(':')[0], b.split(':')[0]) for a, b in pairs if a != b}
    assert {('off', 'full'), ('full', 'sparse'), ('sparse', 'off'), ('sparse', 'full'), ('full', 'off')} <= modes
    assert changes == sum(a != b for a, b in zip(realized, realized[1:]))


def test_table_controller_first_match_and_declared_extrapolation():
    rows = [dict(max_active=8, setting='sparse:6'), dict(max_active=16, max_context=1500, setting='full:6'),
            dict(max_active=16, setting='sparse:4'), dict(setting='off')]
    c = TableController(rows)
    assert c.propose(4, 100, 0).label == 'sparse:6' and c.propose(8, 9999, 0).label == 'sparse:6'
    assert c.propose(12, 1000, 0).label == 'full:6' and c.propose(12, 2000, 0).label == 'sparse:4'
    assert c.propose(17, 10, 0).label == 'off' and c.propose(32, 10, 0).label == 'off'
    assert make_controller(c.spec()).spec() == c.spec()
    assert {s.label for s in controller_settings(c.spec())} == {'sparse:6', 'full:6', 'sparse:4', 'off'}
    with pytest.raises(ValueError):
        TableController([dict(max_active=8, setting='off')])


def test_schedule_and_fixed_controllers():
    c = ScheduleController(['off', 'full:4', 'sparse:6'], period=2, off_period=8)
    assert [c.propose(8, 0, i).label for i in range(7)] == ['off', 'off', 'full:4', 'full:4', 'sparse:6', 'sparse:6', 'off']
    assert c.off_period == 8 and FixedController('full:6').off_period is None
    assert make_controller(dict(type='fixed', setting='off')).propose(1, 0, 5) == Setting('off')


def test_graph_banks_cover_levels_exactly_and_pad_draft_rows():
    banks = graph_banks([4, 6], [4, 8, 16, 32], 32, 256)
    assert banks['draft'] == [4, 8, 16, 24, 32]
    for n in (4, 8, 16, 32):
        for k in (4, 6):
            assert n * (k + 1) in banks['target_scores'] and n * (k + 1) in banks['target_plain']
        assert n in banks['target_plain']
    assert 256 in banks['target_plain'] and banks['target_plain'] == sorted(set(banks['target_plain']))
    for n in range(1, 33):
        assert padded_rows(n, banks['draft'], 8.) in banks['draft']
    assert padded_rows(5, [4, 8], 1.) == 8 and padded_rows(3, [8], 1.) is None and padded_rows(9, [8], 1.) is None
    with pytest.raises(ValueError):
        graph_banks([9], [4], 32, 256)


def _trace(phases, caps, prompt=10):
    base = dict(model='m', model_revision='r', eos_ids=[1], sampling=dict(temperature=.6))
    entries = [dict(observation_id=f'o{i}', prompt_token_ids=[0] * prompt, cap=c, seed=i) for i, c in enumerate(caps)]
    return build_trace(base, entries, phases, 't', 'note')


def test_closed_loop_admission_follows_phase_concurrency_without_fillers():
    trace = _trace([dict(concurrency=2, requests=3), dict(concurrency=4, requests=5)], [100] * 8)
    check_trace(trace)
    pool = ClosedLoopAdmission(trace, max_active=4, kv_capacity=10_000, kmax=6)
    assert pool.admissible() == 2
    a, b = pool.fill(), pool.fill()
    assert (a['slot'], b['slot']) == (0, 1) and pool.admissible() == 0 and pool.target() == 2
    pool.retire(0)
    # One request of the concurrency-2 phase is left; the two after it belong to the concurrency-4 phase.
    assert pool.admissible() == 3
    c = pool.fill()
    assert c['slot'] == 0 and c['phase'] == 0 and pool.target() == 4
    # The next request belongs to the concurrency-4 phase: two more may start at once.
    assert pool.admissible() == 2
    pool.fill(); pool.fill()
    assert pool.admissible() == 0
    for slot in list(pool.active):
        pool.retire(slot)
    assert pool.admissible() == 3 and not pool.done
    for _ in range(3):
        pool.fill()
    assert pool.exhausted and pool.target() == 0
    for slot in list(pool.active):
        pool.retire(slot)
    assert pool.done
    with pytest.raises(ValueError):
        pool.retire(0)


def test_admission_respects_kv_bound_and_rejects_tampered_trace():
    trace = _trace([dict(concurrency=4, requests=4)], [1000] * 4)
    pool = ClosedLoopAdmission(trace, max_active=4, kv_capacity=3200, kmax=6, margin=100)
    assert pool.need(trace['entries'][0]) == 10 + 1000 + 9
    assert pool.admissible() == 3   # 3 * 1019 + 100 < 3200 <= 4 * 1019 + 100
    trace['entries'][0]['cap'] = 5000
    with pytest.raises(ValueError):
        check_trace(trace)
    with pytest.raises(ValueError):
        _trace([dict(concurrency=4, requests=3)], [100] * 4)
    with pytest.raises(ValueError):
        ClosedLoopAdmission(_trace([dict(concurrency=8, requests=4)], [100] * 4), max_active=4, kv_capacity=10_000, kmax=6)


def test_trace_summary_counts_switches_and_occupancy():
    boundaries = [dict(active=4, seconds=1., realized='sparse:6', proposed='sparse:6', transitional=True, tokens=20),
                  dict(active=4, seconds=1., realized='sparse:6', proposed='sparse:6', transitional=False, tokens=22),
                  dict(active=8, seconds=2., realized='off', proposed='off', transitional=False, tokens=64)]
    records = [dict(tokens=50, finish='eos', admitted=0., finished=3.), dict(tokens=56, finish='cap', admitted=1., finished=4.)]
    s = summarize_trace(records, boundaries, 4.)
    assert s['output_tokens'] == 106 and s['tokens_per_second'] == 26.5 and s['switches'] == 1 and s['transitional_rounds'] == 1
    assert s['occupancy_seconds'] == {'4': 2., '8': 2.} and s['by_setting']['off']['tokens'] == 64 and (s['eos'], s['capped']) == (1, 1)


class _Status:
    class ReqExecType:
        class _S:
            def __init__(self, name, value):
                self.name, self.value = name, value
        NORMAL, DRAFT, VERIFY, STALL = _S('NORMAL', 0), _S('DRAFT', 1), _S('VERIFY', 2), _S('STALL', 3)


def _fake_pillar():
    calls = []
    class Pillar:
        _INITIALIZED = 0
        draft_kv_indices_tensor_buf = 'flat'
        page_size = 1
        def get_select_metadata(self, **config):
            calls.append('native_select')
            return dict(ptr=1, num_selected_tokens=7, num_effective_kv_len=3)
        @classmethod
        def dispatch_prepare_fwd_metadata(cls, **kwargs):
            calls.append('native_prepare')
        @classmethod
        def dispatch_attn_fwd(cls, wrappers, attn_fwd_metadata, kv_pool, **kwargs):
            raise AssertionError('replaced')
    return Pillar, calls


class _Torch:
    int32 = 'i32'
    class _T:
        def __init__(self, arr):
            self.values = list(arr)
        def to(self, device, non_blocking=False):
            return self
    @classmethod
    def frombuffer(cls, arr, dtype=None):
        return cls._T(arr)


class _Req:
    def __init__(self, status, n, selected=0, loading=None):
        self.status = status
        ptr = type('P', (), {})()
        ptr.indices = list(range(n)); ptr.len_kv_cache = n; ptr.len_selected_indices_gpu = selected
        ptr.len_loading_indices = n if loading is None else loading
        self.kv_cache_ptr = ptr
    @property
    def len_loading_kv_cache(self):
        return self.kv_cache_ptr.len_loading_indices if self.status.name == 'DRAFT' else len(self.kv_cache_ptr.indices)


def _meta(reqs):
    ptr = array.array('i', [0])
    for r in reqs:
        ptr.append(ptr[-1] + len(r.kv_cache_ptr.indices))
    host = dict(all_kv_indptr=ptr, kv_len_arr=array.array('i', [len(r.kv_cache_ptr.indices) for r in reqs]))
    return host, dict(all_kv_indices='idx')


def test_adaptive_attention_routes_each_role_by_round_plan():
    Pillar, calls = _fake_pillar()
    state = AttentionState()
    S = _Status.ReqExecType
    info, _ = install_adaptive_attention(Pillar, _Status, state, torch_module=_Torch)
    assert Pillar.FULL_DRAFT_ATTENTION == info['draft_attention']
    with pytest.raises(RuntimeError):
        install_adaptive_attention(Pillar, _Status, state, torch_module=_Torch)

    def prepare(reqs):
        host, dev = _meta(reqs)
        Pillar.dispatch_prepare_fwd_metadata(input_metadata=host, input_metadata_tensors=dev, active_requests=reqs, device='cpu')
        return host, dev

    switch = SwitchState()
    plan = switch.plan('sparse:4')        # transitional: full-attention draft, score-recording verify
    state.set_plan(plan)
    host, dev = prepare([_Req(S.DRAFT, 5), _Req(S.DRAFT, 9)])
    assert host['adaptive_path'] == 'full' and list(host['request_type']) == [0, 0] and host['flatten_indices_len'] == 0
    assert list(host['kv_indptr']) == [0, 5, 14] and dev['kv_indices'] == 'idx' and dev['flatten_indices'] == 'flat'
    host, _ = prepare([_Req(S.VERIFY, 5), _Req(S.VERIFY, 9)])
    assert host['adaptive_path'] == 'native' and calls[-1] == 'native_prepare'
    assert Pillar.get_select_metadata(_Req(S.DRAFT, 5).kv_cache_ptr, num_accepted_tokens=2)['num_selected_tokens'] == 7
    switch.commit(plan)
    plan = switch.plan('sparse:4')        # steady sparse
    state.set_plan(plan)
    host, _ = prepare([_Req(S.DRAFT, 9, selected=2, loading=4)])
    assert host['adaptive_path'] == 'native'
    switch.commit(plan)
    plan = switch.plan('full:6')          # immediate switch to full attention
    state.set_plan(plan)
    with pytest.raises(AdaptiveCacheError):
        prepare([_Req(S.DRAFT, 9, selected=2, loading=4)])   # stale sparse state must be reset first
    r = _Req(S.DRAFT, 9, selected=2, loading=4)
    reset_full_context(r.kv_cache_ptr)
    host, _ = prepare([r])
    assert host['adaptive_path'] == 'full'
    host, _ = prepare([_Req(S.VERIFY, 9)])
    assert host['adaptive_path'] == 'full' and list(host['request_type']) == [0]
    ptr = _Req(S.DRAFT, 6).kv_cache_ptr
    ptr.page_size = 1; ptr.selected_indices_ptr = 11
    meta = Pillar.get_select_metadata(ptr, num_accepted_tokens=2)
    assert meta == dict(ptr=11, num_selected_tokens=0, num_effective_kv_len=3) and ptr.len_loading_indices == 6
    host, _ = prepare([_Req(S.NORMAL, 3), _Req(S.NORMAL, 4)])
    assert host['adaptive_path'] == 'full'
    with pytest.raises(AdaptiveCacheError):
        prepare([_Req(S.NORMAL, 3), _Req(S.DRAFT, 4)])
    bad = AttentionState()
    bad_plan = type('P', (), dict(draft_full=False, verify_scores=False, select_sparse=True))()
    with pytest.raises(AdaptiveCacheError):
        bad.set_plan(bad_plan)


def test_reset_full_context_refuses_provisional_suffix():
    ptr = _Req(_Status.ReqExecType.DRAFT, 5).kv_cache_ptr
    ptr.len_kv_cache = 4
    with pytest.raises(AdaptiveCacheError):
        reset_full_context(ptr)
