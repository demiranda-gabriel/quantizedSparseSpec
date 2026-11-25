import array
import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import time

import torch

from qspec.real_modes import ModeEngine
from qspec.real_profile import ComponentProfile
from qspec.real_sampling import commit_round, verify_batched
from test_real_native import Role


def stall_prepare():
    path = Path(__file__).resolve().parents[2] / 'code/third_party/SparseSpec/serve/scheduler/spec_scheduler.py'
    source = path.read_text()
    scheduler = next(node for node in ast.parse(source).body if getattr(node, 'name', '') == 'SpecScheduler')
    method = next(node for node in scheduler.body if getattr(node, 'name', '') == 'prepare_forward_inputs')
    namespace = dict(array=array, Request=SimpleNamespace(ReqExecType=Role),
                     nvtx=SimpleNamespace(range_push=lambda name: None, range_pop=lambda: None))
    exec('from __future__ import annotations\n' + ast.get_source_segment(source, method), namespace)
    return namespace['prepare_forward_inputs']


def run_verify(monkeypatch, fold):
    events = []
    stream = SimpleNamespace(synchronize=lambda: events.append('synchronize'),
        wait_stream=lambda other: events.append('wait_stream'),
        record_event=lambda: events.append('record') or SimpleNamespace(wait=lambda: events.append('wait')))
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: stream)
    monkeypatch.setattr(torch.cuda, 'stream', lambda selected: nullcontext())
    engine = ModeEngine.__new__(ModeEngine)
    engine.fold_stall = fold
    engine.stream = stream
    engine.prof = ComponentProfile(False)
    engine.started, engine.max_seconds = time.perf_counter(), 30
    engine.args, engine.arm = dict(chunk_size=32), 'w4_sparse'
    engine.kv_pool = SimpleNamespace(num_free_pages=100, step=lambda: events.append('flip'),
                                     output_snapshot=lambda metadata: dict(snapshot=1))
    engine.iterations = []
    engine.reset_pipeline()
    requests = [SimpleNamespace(status=Role.VERIFY, real_committed=[4], len_kv_cache=4,
        len_loading_kv_cache=4, kv_cache_ptr=SimpleNamespace(indices=array.array('i', range(4))))
        for _ in range(2)]
    random = torch.Generator().manual_seed(881)
    proposals = torch.tensor([[1, 1], [1, 1]])
    draft = torch.tensor([0., 1.]).expand(2, 2, 2)
    target = draft.clone()
    target[1, 0] = torch.tensor([1., 0.])
    accept = torch.rand(2, 2, generator=random, dtype=torch.float64)
    correction = torch.rand(2, generator=random, dtype=torch.float64)
    metadata = dict(token_indptr=[0, 3, 6])
    inputs = dict(token_ids=torch.zeros(6, dtype=torch.long))
    native_prepare = stall_prepare()
    scheduler = SimpleNamespace(active_requests=requests, async_on=True, sampling_metadata=None)

    def prepare():
        if requests[0].status == Role.STALL:
            events.append('empty_prepare')
            return native_prepare(scheduler)
        return metadata, inputs

    def update(ptr, ids, probs, previous):
        if ptr is not None:
            for request in requests:
                request.status = Role.STALL
            return []
        assert previous['snapshot'] == 1
        result = verify_batched(proposals, draft, probs, accept, correction, bonus_tokens=ids[[2, 5]])
        for index, request in enumerate(requests):
            decision = commit_round(proposals[index].tolist(), result.outputs[index].tolist(),
                                    int(result.first_reject[index]), eos_ids={0}, remaining=8)
            request.real_committed.extend(decision.appended)
            request.status = Role.DRAFT
            events.append((decision.n_accepted, decision.appended_correction, decision.appended_bonus))
        return [requests[-1]]

    scheduler.prepare_forward_inputs, scheduler.update_requests = prepare, update
    class Model:
        _registered = None
        def set_request_roles(self, roles): self._selected = 'target'
        def register_input(self, **tensors): pass
        def __call__(self, **tensors): return target
    class Sampler:
        def prepare(self, *args): pass
        def __call__(self, **kwargs): return torch.ones(6, dtype=torch.long), target
    engine.model, engine.sampler = Model(), Sampler()
    engine.retired = lambda newly: events.append(('retired', len(newly)))
    newly = engine.step(scheduler)
    if not fold:
        assert newly == []
        newly = engine.step(scheduler)
    assert newly == [requests[-1]]
    assert [row['phase'] for row in engine.iterations] == ['verify', 'stall']
    assert [request.real_committed for request in requests] == [[4, 1, 1, 1], [4, 0]]
    assert engine.last_ids is engine.last_probs is engine.last_metadata is None
    return events


def test_fold_keeps_native_empty_prepare_effects_decisions_barriers_and_flips(monkeypatch):
    reference = run_verify(monkeypatch, False)
    folded = run_verify(monkeypatch, True)
    assert reference.count('empty_prepare') == 1
    assert folded.count('flip') == 2
    assert folded == [event for event in reference if event != 'empty_prepare']
