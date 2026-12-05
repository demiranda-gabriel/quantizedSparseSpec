"""Compare native and optimized samplers at identical live logits and native rejection inputs."""
from collections import Counter
from types import SimpleNamespace
import torch
from qspec.real_modes_sampling import ModeSampler
from qspec.real_native_sampling import NativeRealSampler
from qspec.real_sampling import RequestRNG


class AuditedSampler(ModeSampler):
    def __init__(self, engine):
        super().__init__(engine)
        self.reference = NativeRealSampler(engine)
        self.proxies = {}
        self.checked = Counter()

    def prepare(self, scheduler, metadata, selected):
        copies = []
        for request in scheduler.active_requests:
            entry = request.real_entry
            ident = entry['observation_id']
            if ident not in self.proxies:
                self.proxies[ident] = SimpleNamespace(real_rng=RequestRNG(entry['seed']),
                    real_q=[], real_q_roles=[], real_proposals=[], real_targets={})
            shadow = self.proxies[ident]
            for name in ('status', 'len_kv_cache', 'len_token_ids', 'len_input'):
                setattr(shadow, name, getattr(request, name))
            copies.append(shadow)
        self.reference.prepare(SimpleNamespace(active_requests=copies, async_on=scheduler.async_on),
                               metadata, selected)
        super().prepare(scheduler, metadata, selected)

    def __call__(self, logits, sampling_metadata, clip_length):
        actual_ids, actual_probs = super().__call__(logits, sampling_metadata, clip_length)
        expected_ids, expected_probs = self.reference(logits, sampling_metadata, clip_length)
        if not torch.equal(expected_probs, actual_probs) or not torch.equal(expected_ids, actual_ids):
            raise ValueError('Warped probabilities or sampled tokens differ on fixed logits')
        self.checked['logit_rows'] += clip_length
        self.checked['probability_entries'] += actual_probs.numel()
        for shadow in self.reference.scheduler.active_requests:
            shadow.real_targets.clear()
            shadow.real_verify = None
        return actual_ids, actual_probs

    def reject(self, **kwargs):
        shadows = self.reference.scheduler.active_requests
        actual = self.scheduler.active_requests
        if len(shadows) != len(actual):
            raise ValueError('Reference request count differs')
        for request, shadow in zip(actual, shadows):
            if self.proxies[request.real_entry['observation_id']] is not shadow:
                raise ValueError('Reference request order differs')
            shadow.status = request.status
        result = super().reject(**kwargs)
        expected = self.reference.reject(**kwargs)
        if not torch.equal(result, expected):
            raise ValueError('Accepted/correction/bonus token sequences differ')
        for request, shadow in zip(actual, shadows):
            if request.real_first_reject != shadow.real_first_reject:
                raise ValueError('First rejection position differs')
            for label, generator in request.real_rng.generators.items():
                if not torch.equal(generator.get_state(), shadow.real_rng.generators[label].get_state()):
                    raise ValueError('Per-observation RNG stream diverged: ' + label)
            self.checked['accepted_proposals'] += shadow.real_first_reject
            self.checked['bonuses' if shadow.real_first_reject == self.engine.k else 'corrections'] += 1
            shadow.real_q.clear()
            shadow.real_q_roles.clear()
            shadow.real_proposals.clear()
        return result
