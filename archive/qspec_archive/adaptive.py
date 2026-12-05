"""P6 E3 batch-wide adaptive speculation: pure planning logic (no CUDA, no native imports).

A *setting* is one of
  off        target-only decoding, one token per step;
  full:k     4-bit draft with full-context attention, k proposals per round;
  sparse:k   4-bit draft with sparse (budgeted top-k) attention, k proposals per round.
Settings change only at a completed round boundary. Sparse attention needs a selection
computed from target attention scores of the preceding verification, so a switch to
sparse first runs one *transitional* round: full-context draft attention, verification
that records scores, native selection at its end. Everything else switches at once.

Traces are closed-loop: each phase names a target concurrency and a number of requests.
A request is admitted when fewer than the target of *its* phase are active and the
conservative KV bound holds. No fillers; every request is real work.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json

MODES = ('off', 'full', 'sparse')
PROVEN_K = (2, 3, 4, 5, 6, 7)
SCHEMA = 'p6-trace-v1'


def fp(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Setting:
    mode: str
    k: int = 0

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError('Unknown speculation mode')
        if (self.mode == 'off') != (self.k == 0) or (self.mode != 'off' and self.k not in PROVEN_K):
            raise ValueError('Draft length must be a proven length, and absent when speculation is off')

    @property
    def label(self):
        return 'off' if self.mode == 'off' else f'{self.mode}:{self.k}'


def parse_setting(text):
    if isinstance(text, Setting):
        return text
    if text == 'off':
        return Setting('off')
    mode, _, k = text.partition(':')
    if not k.isdigit():
        raise ValueError('Setting must be off, full:<k> or sparse:<k>')
    return Setting(mode, int(k))


@dataclass(frozen=True)
class RoundPlan:
    """What one round actually does. `proposed` is what the controller asked for."""
    proposed: Setting
    mode: str            # off | full | sparse: the draft attention actually used
    k: int
    draft_full: bool     # DRAFT rows read the complete context (kernel tag 0)
    verify_scores: bool  # VERIFY rows record target attention scores (kernel tag 2)
    select_sparse: bool  # native budgeted selection at the end of the round
    transitional: bool   # full-attention round that prepares a requested sparse round

    @property
    def realized(self):
        return Setting(self.mode, self.k)


class SwitchState:
    """Maps proposals to executable rounds and tracks sparse-selection readiness."""

    def __init__(self):
        self.selection_ready = False
        self.previous = None

    def plan(self, proposal):
        proposal = parse_setting(proposal)
        if proposal.mode == 'off':
            return RoundPlan(proposal, 'off', 0, False, False, False, False)
        if proposal.mode == 'full':
            return RoundPlan(proposal, 'full', proposal.k, True, False, False, False)
        if self.selection_ready:
            return RoundPlan(proposal, 'sparse', proposal.k, False, True, True, False)
        return RoundPlan(proposal, 'full', proposal.k, True, True, True, True)

    def commit(self, plan):
        """Call once the planned round has completed (or, for off, once it has started)."""
        self.selection_ready = plan.select_sparse
        changed = self.previous is not None and plan.realized != self.previous
        self.previous = plan.realized
        return changed


# ---------------------------------------------------------------- controllers

class FixedController:
    kind = 'fixed'

    def __init__(self, setting):
        self.setting = parse_setting(setting)
        self.off_period = None

    def propose(self, active, median_context, boundary):
        return self.setting

    def spec(self):
        return dict(type='fixed', setting=self.setting.label)


class TableController:
    """Frozen lookup: first row whose bounds contain the current load.

    rows: [{'max_active': int, 'max_context': int | None, 'setting': str}, ...] in priority order.
    The last row must be unbounded. Ties cannot occur: the first matching row wins.
    """
    kind = 'table'

    def __init__(self, rows):
        if not rows:
            raise ValueError('Empty controller table')
        self.rows = []
        for row in rows:
            if set(row) - {'max_active', 'max_context', 'setting'}:
                raise ValueError('Unknown controller table field')
            self.rows.append((row.get('max_active'), row.get('max_context'), parse_setting(row['setting'])))
        if self.rows[-1][0] is not None or self.rows[-1][1] is not None:
            raise ValueError('Last controller row must be unbounded (declared extrapolation)')
        self.off_period = None

    def propose(self, active, median_context, boundary):
        for max_active, max_context, setting in self.rows:
            if (max_active is None or active <= max_active) and (max_context is None or median_context <= max_context):
                return setting
        raise AssertionError('unreachable')

    def spec(self):
        return dict(type='table', rows=[dict(max_active=a, max_context=c, setting=s.label) for a, c, s in self.rows])


class ScheduleController:
    """Forced switching for overhead measurement: cycle through settings, `period` boundaries each.

    While speculation is off the engine forces a boundary every `off_period` steps so the
    schedule can advance without waiting for a completion.
    """
    kind = 'schedule'

    def __init__(self, settings, period=1, off_period=32):
        self.settings = [parse_setting(s) for s in settings]
        if not self.settings or period < 1 or off_period < 1:
            raise ValueError('Invalid forced schedule')
        self.period = period
        self.off_period = off_period

    def propose(self, active, median_context, boundary):
        return self.settings[(boundary // self.period) % len(self.settings)]

    def spec(self):
        return dict(type='schedule', settings=[s.label for s in self.settings], period=self.period, off_period=self.off_period)


def make_controller(spec):
    kind = spec.get('type')
    if kind == 'fixed':
        return FixedController(spec['setting'])
    if kind == 'table':
        return TableController(spec['rows'])
    if kind == 'schedule':
        return ScheduleController(spec['settings'], spec.get('period', 1), spec.get('off_period', 32))
    raise ValueError('Unknown controller type')


def controller_settings(spec):
    """Every setting a controller can propose (for graph banks and proof checks)."""
    kind = spec.get('type')
    if kind == 'fixed':
        return [parse_setting(spec['setting'])]
    if kind == 'table':
        return [parse_setting(r['setting']) for r in spec['rows']]
    if kind == 'schedule':
        return [parse_setting(s) for s in spec['settings']]
    raise ValueError('Unknown controller type')


# ---------------------------------------------------------------- graph banks

DRAFT_ROWS = (4, 8, 16, 24, 32)   # Marlin GEMM row counts with a passing packed-weight proof


def graph_banks(ks, levels, max_active, prefill_cap):
    """Shared by every arm of one comparison: exact sizes at the declared load levels.

    target_plain: NORMAL decode, prefill chunks and VERIFY without score recording.
    target_scores: VERIFY that records scores (only verification sizes).
    draft: gated Marlin row counts up to max_active; smaller batches pad up.
    """
    ks = sorted(set(ks))
    levels = sorted(set(levels) | {max_active})
    if any(k not in PROVEN_K for k in ks) or any(not 1 <= n <= max_active for n in levels) or max_active > max(DRAFT_ROWS):
        raise ValueError('Unsupported bank geometry')
    verify = sorted({n * (k + 1) for n in levels for k in ks})
    small = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32}
    plain = sorted({n for n in small | set(levels) if n <= max(max_active, 32)} | set(verify) | {prefill_cap})
    top = min(x for x in DRAFT_ROWS if x >= max_active)
    return dict(target_plain=plain, target_scores=verify, draft=[r for r in DRAFT_ROWS if r <= top])


def padded_rows(n, bank, ratio):
    """Mirror of the native graph choice: smallest captured size c >= n with (c-n)/n < ratio, else None (eager)."""
    for c in sorted(bank):
        if c >= n:
            return c if (c - n) / n < ratio else None
    return None


# ---------------------------------------------------------------- traces

def build_trace(base, entries, phases, name, note):
    """entries: workload entries, each with an integer `cap`; phases: [{'concurrency': c, 'requests': n}]."""
    if sum(p['requests'] for p in phases) != len(entries):
        raise ValueError('Phase request counts must cover the trace')
    if any(type(p['concurrency']) is not int or p['concurrency'] < 1 or p['requests'] < 1 for p in phases):
        raise ValueError('Invalid phase')
    ids = [e['observation_id'] for e in entries]
    if len(set(ids)) != len(ids) or any(type(e.get('cap')) is not int or e['cap'] < 16 for e in entries):
        raise ValueError('Trace entries need unique identifiers and integer caps')
    trace = {key: base[key] for key in ('model', 'model_revision', 'eos_ids', 'sampling')}
    trace.update(schema=SCHEMA, name=name, note=note, phases=phases, entries=entries,
                 admission='closed loop: admit while active < concurrency of the next request\'s phase and the KV bound holds; FIFO; no fillers')
    trace['fingerprint'] = fp(trace)
    return trace


def check_trace(trace):
    if trace.get('schema') != SCHEMA or fp({k: v for k, v in trace.items() if k != 'fingerprint'}) != trace.get('fingerprint'):
        raise ValueError('Corrupt or unsupported trace')
    return trace


class ClosedLoopAdmission:
    """FIFO closed-loop admission with a conservative KV page bound. Slot ids are reused lowest-first."""

    def __init__(self, trace, *, max_active, kv_capacity, kmax, margin=1024):
        check_trace(trace)
        self.entries = trace['entries']
        self.phase_of = [i for i, p in enumerate(trace['phases']) for _ in range(p['requests'])]
        self.concurrency = [p['concurrency'] for p in trace['phases']]
        if max(self.concurrency) > max_active:
            raise ValueError('Trace concurrency exceeds the admitted maximum')
        self.max_active = max_active
        self.kv_capacity = kv_capacity
        self.kmax = kmax
        self.margin = margin
        self.next = 0
        self.active = {}
        self.completed = set()
        for entry in self.entries:
            if self.need(entry) + margin >= kv_capacity:
                raise ValueError('A single request cannot fit the KV pool')

    def need(self, entry):
        return len(entry['prompt_token_ids']) + entry['cap'] + self.kmax + 3

    @property
    def done(self):
        return len(self.completed) == len(self.entries)

    @property
    def exhausted(self):
        return self.next == len(self.entries)

    @property
    def committed(self):
        return sum(self.need(e) for e in self.active.values())

    def target(self):
        return 0 if self.exhausted else self.concurrency[self.phase_of[self.next]]

    def admissible(self):
        """How many of the next requests may start now."""
        count = 0
        active = len(self.active)
        committed = self.committed
        index = self.next
        while index < len(self.entries):
            entry = self.entries[index]
            if active >= min(self.concurrency[self.phase_of[index]], self.max_active):
                break
            if committed + self.need(entry) + self.margin >= self.kv_capacity:
                break
            committed += self.need(entry)
            active += 1
            index += 1
            count += 1
        return count

    def fill(self):
        if self.exhausted:
            raise ValueError('No request left to admit')
        slot = min(set(range(self.max_active)) - set(self.active))
        entry = dict(self.entries[self.next], slot=slot, scored=True, phase=self.phase_of[self.next], order=self.next)
        self.next += 1
        self.active[slot] = entry
        return entry

    def retire(self, slot):
        if slot not in self.active:
            raise ValueError('Cannot retire a vacant slot')
        entry = self.active.pop(slot)
        if entry['observation_id'] in self.completed:
            raise ValueError('Request completed twice')
        self.completed.add(entry['observation_id'])
        return entry


# ---------------------------------------------------------------- summaries

def summarize_trace(records, boundaries, elapsed):
    """records: [{'tokens': n, 'finish': 'eos'|'cap', 'admitted': t, 'finished': t}], times relative to trace start."""
    if elapsed <= 0 or not records:
        raise ValueError('Empty trace summary')
    tokens = sum(r['tokens'] for r in records)
    latency = sorted(r['finished'] - r['admitted'] for r in records)
    occupancy = {}
    settings = {}
    for b in boundaries:
        occupancy[b['active']] = occupancy.get(b['active'], 0.) + b['seconds']
        entry = settings.setdefault(b['realized'], dict(seconds=0., tokens=0, rounds=0, request_rounds=0))
        entry['seconds'] += b['seconds']
        entry['tokens'] += b['tokens']
        entry['rounds'] += 1
        entry['request_rounds'] += b['active'] if b['realized'] != 'off' else 0
    switches = sum(1 for a, b in zip(boundaries, boundaries[1:]) if a['realized'] != b['realized'])
    return dict(seconds=elapsed, output_tokens=tokens, tokens_per_second=tokens / elapsed, requests=len(records),
                eos=sum(r['finish'] == 'eos' for r in records), capped=sum(r['finish'] == 'cap' for r in records),
                latency=dict(mean=sum(latency) / len(latency), median=latency[len(latency) // 2], max=latency[-1]),
                occupancy_seconds={str(k): v for k, v in sorted(occupancy.items())},
                by_setting=settings, switches=switches,
                transitional_rounds=sum(1 for b in boundaries if b.get('transitional')),
                proposed_differs=sum(1 for b in boundaries if b['proposed'] != b['realized']))
