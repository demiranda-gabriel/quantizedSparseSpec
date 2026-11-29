"""CPU checks for the opt-in fair request loading (prefill chunk sized per refill event)."""
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
import torch
from qspec.real_modes import ModeEngine, REFILL_PER_EVENT, refill_chunk
from qspec.real_workload import RefillPool

ROOT = Path(__file__).resolve().parents[1]


def test_refill_chunk_shares_the_query_budget_among_admitted_requests():
    assert refill_chunk(256, 32) == 8          # a full first fill equals the original 256 // batch
    assert refill_chunk(256, 16) == 16
    assert refill_chunk(256, 1) == 256         # one refilled request no longer crawls at 8 tokens per step
    assert refill_chunk(240, 24) == 10         # batch 24 graph bank is 240 queries
    assert refill_chunk(240, 7) == 34 and 34 * 7 <= 240
    assert refill_chunk(4, 9) == 1
    for cap, admitted in ((256, 0), (0, 4), (256., 4), (256, True)):
        with pytest.raises(ValueError):
            refill_chunk(cap, admitted)
    for cap in (240, 256):
        for admitted in range(1, 33):
            assert refill_chunk(cap, admitted) * admitted <= cap


class FakeRequest:
    def __init__(self, entry):
        self.real_entry = entry
        self.len_input = len(entry['prompt_token_ids'])
        self.len_kv_cache = 0
        self.len_token_ids = self.len_input
        self.prefilled = False
        self.status = NS(name='NORMAL')


def fake_engine(monkeypatch, per_event, batch=8, prompt=249, active_slots=()):
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    entries = [dict(observation_id='o%d' % i, prompt_token_ids=list(range(prompt)), source_seed=i, seed=i) for i in range(40)]
    engine = object.__new__(ModeEngine)
    engine.batch = batch
    engine.arm = 'w4_full'
    engine.workload = dict(entries=entries)
    engine.pool = RefillPool(entries, batch)
    engine.args = dict(chunk_size=256 // batch)
    engine.prefill_cap = engine.args['chunk_size'] * batch
    engine.refill_chunk_per_event = per_event
    engine.refill_events = []
    engine.steps = []
    live = []
    for slot in active_slots:
        r = FakeRequest(engine.pool.fill(slot))
        r.prefilled = True
        live.append(r)
    engine.scheduler = NS(active_requests=live)
    engine.reset_pipeline = lambda: None
    engine.make_request = lambda slot: FakeRequest(engine.pool.fill(slot))

    def new_scheduler(async_on):
        boot = NS(active_requests=[], _args=dict(engine.args))
        boot.add_request = boot.active_requests.append
        return boot
    engine.new_scheduler = new_scheduler

    def step(boot, prefill=False):
        assert prefill
        chunk = boot._args['chunk_size']
        rows = 0
        for r in boot.active_requests:
            n = min(chunk, r.len_token_ids - r.len_kv_cache)
            rows += n
            r.len_kv_cache += n
            if r.len_kv_cache == r.len_input:
                r.len_token_ids += 1   # first sampled token is pending
                r.prefilled = True
        engine.steps.append(rows)
    engine.step = step
    return engine


def test_default_refill_keeps_the_original_chunk(monkeypatch):
    engine = fake_engine(monkeypatch, False, active_slots=range(1, 8))
    engine.refill()
    assert engine.refill_events == []
    assert len(engine.steps) == 8 and max(engine.steps) == 32   # ceil(249 / 32) steps for one request
    assert [r.real_entry['slot'] for r in engine.scheduler.active_requests] == list(range(8))


def test_per_event_refill_of_one_request_takes_one_step(monkeypatch):
    engine = fake_engine(monkeypatch, True, active_slots=range(1, 8))
    engine.refill()
    assert engine.refill_events == [dict(admitted=1, chunk=256)]
    assert engine.steps == [249]
    assert [r.real_entry['slot'] for r in engine.scheduler.active_requests] == list(range(8))


def test_per_event_full_first_fill_matches_the_default(monkeypatch):
    default = fake_engine(monkeypatch, False)
    default.refill()
    fair = fake_engine(monkeypatch, True)
    fair.refill()
    assert fair.refill_events == [dict(admitted=8, chunk=32)]
    assert fair.steps == default.steps and max(fair.steps) <= 256


def test_per_event_never_exceeds_the_prefill_graph_bank(monkeypatch):
    for batch in (8, 16, 24, 32):
        for vacant in range(1, batch + 1):
            engine = fake_engine(monkeypatch, True, batch=batch, active_slots=range(vacant, batch))
            engine.refill()
            assert max(engine.steps) <= engine.prefill_cap
            assert engine.refill_events[0]['admitted'] == vacant
            assert len(engine.scheduler.active_requests) == batch


def test_guard_counts_the_boot_scheduler_chunk(monkeypatch):
    engine = fake_engine(monkeypatch, True)
    engine.kv_pool = NS(num_free_pages=200)
    request = NS(status=NS(name='NORMAL'), len_token_ids=249, len_kv_cache=0)
    boot = NS(active_requests=[request], _args=dict(chunk_size=256))
    with pytest.raises(MemoryError):
        engine.guard(boot)            # 249 pages needed this step, not 32
    engine.refill_chunk_per_event = False
    engine.guard(boot)                # original accounting unchanged: min(249, 32) pages


def test_controller_records_the_policy_only_when_requested():
    # The controller installs a process-wide manifest loader on import, so it is checked as text.
    source = (ROOT / 'scripts/benchmark_real_8b.py').read_text()
    assert ('REFILL_PER_EVENT=%r\n' % REFILL_PER_EVENT) in source
    assert "if getattr(a,'refill_chunk_per_event',False):cfg['refill_policy']=REFILL_PER_EVENT" in source
    worker = (ROOT / 'scripts/real_8b_worker.py').read_text()
    assert "refill_chunk_per_event=cfg.get('refill_policy')==REFILL_PER_EVENT" in worker
    assert "chunk_size=cfg['prefill_query_cap']//unit['batch']" in worker   # first fill and default runs unchanged
