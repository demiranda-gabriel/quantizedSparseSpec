"""P6 E3 adaptive engine: batch-wide draft type and draft length chosen at round boundaries,
variable occupancy without fillers. GPU worker only; the per-step driver is the unchanged
`ModeEngine.step`, so sampling, rejection, rollback and selection guards are the P5 code.

Boundary state (the only place where anything changes): every live request has committed
its last round, holds exactly one pending real token (len_kv_cache == len_token_ids - 1),
has no outstanding asynchronous forward, and its KV history was written by the target.
"""
from __future__ import annotations
import time
import statistics
import torch
from qspec.real_modes import ModeEngine, terminal_normal
from qspec.real_sampling import RequestRNG
from qspec_archive.adaptive import ClosedLoopAdmission, SwitchState
from qspec_archive.adaptive_cache import reset_full_context


class AdaptiveInvariantError(RuntimeError):
    pass


class AdaptiveEngine(ModeEngine):
    def __init__(self, model, kv_pool, trace, controller, state, args, max_seconds, *, kmax, max_active,
                 timing_only=False, profile_components=False, audit=False):
        workload = dict(entries=trace['entries'], eos_ids=trace['eos_ids'],
                        sampling=dict(trace['sampling'], max_new_tokens=max(e['cap'] for e in trace['entries'])))
        super().__init__(model, kv_pool, workload, 'w4_sparse', 4, kmax, args, max_seconds,
                         timing_only=timing_only, profile_components=profile_components,
                         stage_rows=True, parallel_cdf=True, fold_stall=True)
        from serve.scheduler.scheduler import BaseScheduler
        from serve.request.kv_cache_ptr.pillar import PillarCachePtr
        self.Pillar = PillarCachePtr
        self.controller = controller
        self.state = state
        self.kmax = kmax
        self.max_active = max_active
        self.audit = audit
        self.switch = SwitchState()
        self.pool = ClosedLoopAdmission(trace, max_active=max_active, kv_capacity=int(kv_pool.capacity), kmax=kmax)
        self.args['max_batch_size'] = max_active
        self.prefill_cap = self.args['chunk_size'] * max_active
        self.target_only = True
        self.plan = None
        self.boundaries = []
        self.boundary_index = 0
        self.token_count = 0
        self.draws = {}
        engine = self
        Base = self.scheduler_class

        class AdaptiveSpec(Base):
            def is_request_complete(self, request, check_idx=-1):
                engine.cap = request.real_cap
                return super().is_request_complete(request, check_idx)

            def verify_outputs(self, request, output_token_ids, **kwargs):
                engine.cap = request.real_cap
                metadata = super().verify_outputs(request, output_token_ids, **kwargs)
                engine.rounds[-1].update(setting=engine.plan.realized.label, proposed_setting=engine.plan.proposed.label,
                                         boundary=engine.boundary_index, active=engine.batch)
                request.real_rounds.append(engine.rounds[-1]['proposed'])
                return metadata

            def update_requests(self, token_indptr, ids, probs, metadata):
                if engine.target_only:
                    # Target-only decoding and prefill: the base scheduler's NORMAL bookkeeping, no draft transition.
                    return BaseScheduler.update_requests(self, token_indptr, ids, probs, metadata)
                return super().update_requests(token_indptr, ids, probs, metadata)

        self.scheduler_class = AdaptiveSpec
        self.scheduler = self.new_scheduler(async_on=True)
        self.reset_pipeline()
        if audit:
            draw = self.sampler._draw
            def counted(request, label, count):
                counters = self.draws.setdefault(request.real_entry['observation_id'], dict(target=0, proposal=0, accept=0, correction=0))
                counters[label] += count
                return draw(request, label, count)
            self.sampler._draw = counted

    # ------------------------------------------------------------ per-request cap plumbing
    def append(self, r, ids, rows):
        self.cap = r.real_cap
        before = len(r.real_committed)
        super().append(r, ids, rows)
        self.token_count += len(r.real_committed) - before

    def retired(self, requests):
        now = time.perf_counter() - self.started
        for r in requests:
            r.real_finished_at = now
        super().retired(requests)
        if self.audit:
            for r in requests:
                self.check_draws(r)

    def check_draws(self, r):
        counters = self.draws.get(r.real_entry['observation_id'])
        proposed = sum(r.real_rounds)
        if counters is None or counters['proposal'] != proposed or counters['accept'] != proposed or counters['correction'] != len(r.real_rounds):
            raise AdaptiveInvariantError('Per-request random stream counters differ from its committed rounds')
        if counters['target'] < 1 + len(r.real_rounds):
            raise AdaptiveInvariantError('Target stream advanced less than the committed target samples')

    def drain_full(self):
        """Resolve the one outstanding target-only lookahead without launching another forward."""
        self.stream.synchronize()
        active = list(self.scheduler.active_requests)
        if self.last_ids is not None and active:
            self.scheduler.update_metadata_host(None, None, self.last_ids)
            self.collect_normal(active)
            newly = []
            for r in active:
                if terminal_normal(r, self.eos_ids, r.real_cap):
                    r.retire()
                    newly.append(r)
            self.scheduler.active_requests = [r for r in active if r not in newly]
            self.retired(newly)
        self.reset_pipeline()

    # ------------------------------------------------------------ admission
    def make_request(self):
        entry = self.pool.fill()
        r = self.Request(entry['prompt_token_ids'], entry['cap'])
        r.request_id = self.serial
        self.serial += 1
        r.real_entry = entry
        r.real_cap = entry['cap']
        r.real_rng = RequestRNG(entry['seed'])
        r.real_finish = 'none'
        r.real_committed = []
        r.real_trace = []
        r.real_targets = {}
        r.real_q = []
        r.real_proposals = []
        r.real_q_roles = []
        r.real_verify = None
        r.real_rounds = []
        r.real_admitted_at = time.perf_counter() - self.started
        r.attach_kv_pool(self.kv_pool)
        return r

    def admit(self):
        """Prefill every request the closed-loop schedule allows. Call only at a boundary."""
        if not self.pool.admissible():
            return 0
        torch.cuda.synchronize()
        self.reset_pipeline()
        ready = list(self.scheduler.active_requests)
        admitted = 0
        previous = self.target_only
        self.target_only = True
        try:
            while True:
                count = self.pool.admissible()
                if not count:
                    break
                boot = self.new_scheduler(async_on=False)
                boot._args['chunk_size'] = max(1, self.prefill_cap // count)
                for _ in range(count):
                    r = self.make_request()
                    boot.add_request(r)
                    r.cur_spec_idx = 0
                    r.initial_idx = 0
                admitted += count
                while boot.active_requests:
                    self.step(boot, prefill=True)
                    remaining = []
                    for r in boot.active_requests:
                        if r.prefilled:
                            if r.len_kv_cache != r.len_token_ids - 1 or r.status.name != 'NORMAL':
                                raise AdaptiveInvariantError('Prefill pending-token invariant failed')
                            ready.append(r)
                        else:
                            remaining.append(r)
                    boot.active_requests = remaining
                if admitted > 4 * len(self.pool.entries):
                    raise AdaptiveInvariantError('Admission made no progress')
        finally:
            self.target_only = previous
        self.scheduler.active_requests = sorted(ready, key=lambda r: r.real_entry['slot'])
        self.reset_pipeline()
        return admitted

    # ------------------------------------------------------------ switching
    def apply(self, plan):
        """Put every live request into the state the planned round needs. Boundary only."""
        scheduler = self.scheduler
        Status = self.Request.ReqExecType
        if self.last_ids is not None or self.model._registered is not None:
            raise AdaptiveInvariantError('Setting change with an outstanding forward')
        if plan.mode == 'off':
            for r in scheduler.active_requests:
                if r.status is Status.DRAFT:
                    r.status = Status.NORMAL
            self.target_only = True
        else:
            for r in scheduler.active_requests:
                if r.status is Status.NORMAL:
                    if isinstance(r.kv_cache_ptr, self.Pillar):
                        reset_full_context(r.kv_cache_ptr)
                    else:
                        r.kv_cache_ptr, _ = self.Pillar.from_kv_cache(r.kv_cache_ptr, **scheduler.spec_cache_args)
                    r.status = Status.DRAFT
                    r.cur_spec_idx = 0
                    r.initial_idx = 0
                    r.len_draft_probs = 0
                if plan.draft_full:
                    reset_full_context(r.kv_cache_ptr)
            scheduler.spec_stride = plan.k
            self.k = plan.k
            self.target_only = False
        self.state.set_plan(plan)
        self.batch = len(scheduler.active_requests)
        self.plan = plan

    def check_boundary(self, plan):
        expected = 'NORMAL' if plan.mode == 'off' else 'DRAFT'
        pages = 0
        for r in self.scheduler.active_requests:
            ptr = r.kv_cache_ptr
            pages += len(ptr.indices)
            if (r.status.name != expected or r.len_kv_cache != r.len_token_ids - 1 or len(ptr.indices) != ptr.len_kv_cache
                    or r.token_ids[-1] < 0 or hasattr(r, 'token_indptr') or r.real_finish != 'none'
                    or len(r.real_committed) != r.len_token_ids - r.len_input or len(r.real_committed) >= r.real_cap):
                raise AdaptiveInvariantError('Round boundary invariant failed for ' + r.real_entry['observation_id'])
            if expected == 'DRAFT' and (r.cur_spec_idx != 0 or r.initial_idx != 0 or r.len_draft_probs != 0 or r.real_q or r.real_verify is not None):
                raise AdaptiveInvariantError('Speculative round left provisional state behind')
        if self.last_ids is not None or self.model._registered is not None:
            raise AdaptiveInvariantError('Outstanding forward at a round boundary')
        if pages + self.kv_pool.num_free_pages != self.kv_pool.capacity:
            raise AdaptiveInvariantError('KV pages leaked or shared across requests')

    # ------------------------------------------------------------ rounds
    def run_round(self, plan):
        for _ in range(plan.k):
            if self.step(self.scheduler):
                raise AdaptiveInvariantError('Request completed inside the draft phase')
        self.step(self.scheduler)   # VERIFY with the folded STALL: rejection, rollback, selection, retirement

    def run_off(self):
        period = self.controller.off_period
        steps = 0
        while self.scheduler.active_requests:
            newly = self.step(self.scheduler)
            steps += 1
            if newly or (period and steps >= period):
                break
        self.drain_full()

    def run(self):
        torch.cuda.synchronize()
        self.started = time.perf_counter()
        self.prof.call('refill', self.admit)
        while self.scheduler.active_requests or not self.pool.exhausted:
            active = self.scheduler.active_requests
            if not active:
                if not self.admit():
                    raise AdaptiveInvariantError('Trace stalled with requests left and nothing admissible')
                continue
            entered = time.perf_counter()
            tokens = self.token_count
            done = len(self.completed)
            count = len(active)
            context = statistics.median(r.len_kv_cache for r in active)
            proposal = self.controller.propose(count, context, self.boundary_index)
            plan = self.switch.plan(proposal)
            self.apply(plan)
            if plan.mode == 'off':
                self.run_off()
            else:
                self.run_round(plan)
            self.switch.commit(plan)
            self.check_boundary(plan)
            retired = len(self.completed) - done
            admitted = self.prof.call('refill', self.admit)
            self.boundaries.append(dict(index=self.boundary_index, start=entered - self.started, seconds=time.perf_counter() - entered,
                active=count, median_context=context, proposed=plan.proposed.label, realized=plan.realized.label,
                transitional=plan.transitional, tokens=self.token_count - tokens, retired=retired, admitted=admitted))
            self.boundary_index += 1
        torch.cuda.synchronize()
        self.elapsed = time.perf_counter() - self.started
        self.profile_summary = self.prof.summary()
        if not self.pool.done or self.scheduler.active_requests:
            raise AdaptiveInvariantError('Trace ended with unfinished requests')
        return self.completed, []
