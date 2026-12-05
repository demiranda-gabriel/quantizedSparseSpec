from types import SimpleNamespace
import pytest
import torch
from qspec_archive.overhead_audit import AuditedSampler
from qspec.real_profile import ComponentProfile
from qspec.real_sampling import RequestRNG
from test_real_native import Role


@pytest.mark.parametrize('arm', ['w4_sparse', 'w4_full'])
def test_live_oracle_counts_and_rejects_a_changed_draw(arm):
    engine = SimpleNamespace(stage_rows=True, parallel_cdf=True, timing_only=True, batch=2, k=1,
        arm=arm, prof=ComponentProfile(False), warp=dict(temperature=.6, top_k=20, top_p=.95),
        model=SimpleNamespace(target=object(), draft=object(), device='cpu'))
    requests = [SimpleNamespace(real_entry=dict(seed=index, observation_id=str(index)),
        real_rng=RequestRNG(index), status=Role.DRAFT, len_kv_cache=4, len_token_ids=4, len_input=3)
        for index in range(2)]
    scheduler = SimpleNamespace(active_requests=requests, async_on=True)
    sampler = AuditedSampler(engine)
    sampler.prepare(scheduler, dict(token_indptr=[0, 1, 2]), engine.model.draft)
    ids, draft = sampler(torch.tensor([[0., 80.], [0., 80.]]), None, 2)
    for request in requests:
        request.status = Role.VERIFY
    sampler.prepare(scheduler, dict(token_indptr=[0, 2, 4]), engine.model.target)
    bonus, target = sampler(torch.tensor([[0., 80.], [0., 80.], [80., 0.], [0., 80.]]), None, 4)
    for request in requests:
        request.status = Role.STALL
    sampler.reject(draft_token_ids=ids.int(), num_draft_tokens=[1, 1],
                   cu_num_draft_tokens=torch.tensor([1, 2]), max_spec_len=2, draft_probs=draft,
                   target_probs=target[::2], bonus_token_ids=bonus[1::2])
    assert sampler.checked['accepted_proposals'] == sampler.checked['bonuses'] == sampler.checked['corrections'] == 1
    for request in requests:
        request.status = Role.DRAFT
    sampler.prepare(scheduler, dict(token_indptr=[0, 1, 2]), engine.model.draft)
    sampler.engine.parallel_cdf = False
    sampler._sample = lambda probs, uniforms: torch.zeros(2, dtype=torch.long)
    with pytest.raises(ValueError, match='sampled tokens differ'):
        sampler(torch.tensor([[0., 80.], [0., 80.]]), None, 2)
