import copy
import pytest
from qspec.native_phases import PhaseRecorder,cycles,summarize,admit_oracle_batch
from types import SimpleNamespace


def test_lazy_oracle_is_repeated_before_first_forward():
    scheduler=SimpleNamespace(admit_policy='oracle',active_requests=[],max_batch_size=8)
    pending=list(range(10))
    def lazy(s,requests):s.active_requests.append(requests.pop(0))
    admit_oracle_batch(scheduler,pending,lazy)
    assert scheduler.active_requests==list(range(8)) and pending==[8,9]


def test_bulk_admission_keeps_native_capacity_check_and_stops_on_no_progress():
    scheduler=SimpleNamespace(admit_policy='oracle',active_requests=[],max_batch_size=8)
    pending=list(range(8));calls=[]
    def lazy(s,requests):
        calls.append(1)
        if len(s.active_requests)<3:s.active_requests.append(requests.pop(0))
    admit_oracle_batch(scheduler,pending,lazy)
    assert len(calls)==4 and len(scheduler.active_requests)==3 and len(pending)==5


def test_synchronized_profile_rejects_other_admission_policy():
    scheduler=SimpleNamespace(admit_policy='offloading')
    with pytest.raises(ValueError,match='oracle'):
        admit_oracle_batch(scheduler,[1],lambda *_:None)


def row(phase,batch=1,**kw):
    return dict(phase=phase,batch=batch,context_min=1040,context_max=1040,completed=0,
                wall_ms=2. if phase=='draft' else 5.,components_wall_ms={'model':3.},device_ms={},rounds=[],**kw)


def cycle(k=2,batch=1):
    rows=[row('draft',batch) for _ in range(k)]+[row('verify',batch)]
    rows[-1]['device_ms']={'score':2.,'select':1.,'rejection':.1}
    rows[-1]['rounds']=[dict(n_proposed=k,n_appended=k+1,terminal_reason='none',cold=False) for _ in range(batch)]
    return rows


def test_nested_score_is_counted_once_in_inclusive_verify_forward():
    valid,excluded=cycles(cycle(),1,2)
    assert not excluded
    c=valid[0]
    assert c['cycle_ms']==9 and c['draft_step_ms']==2
    assert c['verify_forward_including_score_ms']==3 and c['other_verify_ms']==2
    assert c['score_device_ms']==2 and c['select_device_ms']==1
    assert 2*c['draft_step_ms']+c['verify_forward_including_score_ms']+c['other_verify_ms']==c['cycle_ms']


@pytest.mark.parametrize('case',['cold','terminal','partial','cross_band','wrong_k'])
def test_invalid_cycles_not_used_for_matched_costs(case):
    rows=cycle(batch=8)
    if case=='cold':rows[-1]['rounds'][0]['cold']=True
    if case=='terminal':rows[-1]['rounds'][0]['terminal_reason']='eos'
    if case=='partial':rows[0]['batch']=7
    if case=='cross_band':rows[-1]['context_max']=1300
    if case=='wrong_k':rows[-1]['rounds'][0]['n_proposed']=1
    valid,excluded=cycles(rows,8,2)
    assert not valid and excluded


def test_mixed_work_does_not_become_a_pure_draft_cost():
    rows=cycle();rows.insert(1,row('mixed'))
    valid,excluded=cycles(rows,1,2)
    assert not valid and excluded['interrupted_phase']==1


def result(mode,rows):
    return dict(unit=dict(name=mode,batch=1,mode=mode),config=dict(k=2),iterations=rows)


def test_normalized_ledger_requires_twenty_target_steps_and_twenty_sparse_cycles():
    target=[dict(row('target'),wall_ms=1.) for _ in range(20)]
    sparse=cycle()*20
    out=summarize([result('full',target),result('pillar',sparse)])
    ledger=out['groups'][0]['ledger']
    assert ledger['c']==2 and ledger['v_including_score']==3 and ledger['o_other']==2
    assert ledger['native_serialized_S']==pytest.approx(3/9)
    assert ledger['identity_residual_ms']==0
    assert summarize([result('full',target[:19]),result('pillar',sparse)])['groups'][0]['ledger'] is None


def test_context_bands_are_matched_and_missing_target_stays_missing():
    target=[dict(row('target'),wall_ms=1.,context_min=1400,context_max=1400) for _ in range(20)]
    out=summarize([result('full',target),result('pillar',cycle()*20)])
    assert len(out['groups'])==2 and all(r['ledger'] is None for r in out['groups'])


def test_inconsistent_inclusive_accounting_rejected():
    rows=cycle();rows[-1]['components_wall_ms']['model']=6
    with pytest.raises(ValueError,match='accounting'):cycles(rows,1,2)


class Clock:
    t=0.
    def __call__(self):return self.t
    def advance(self,x):self.t+=x


class FakeCuda:
    def __init__(self,clock):self.clock=clock
    def synchronize(self):self.clock.advance(.0001)
    def Event(self,enable_timing):
        clock=self.clock
        class Event:
            def record(self):self.t=clock()
            def elapsed_time(self,other):return (other.t-self.t)*1000
        return Event()


def test_clock_and_event_recorder_keeps_nested_device_spans_separate():
    clock=Clock();rec=PhaseRecorder(FakeCuda(clock),clock);rec.enabled=True
    rec.start(dict(phase='verify',batch=1,context_min=1040,context_max=1040))
    rec.wall('model',lambda:rec.device('score',lambda:clock.advance(.002)))
    rec.wall('update',lambda:rec.device('select',lambda:clock.advance(.001)))
    rec.finish();r=rec.rows[0]
    assert r['device_ms']['score']==pytest.approx(2.)
    assert r['device_ms']['select']==pytest.approx(1.)
    assert r['components_wall_ms']['model']>=2.
    assert r['wall_ms']>=sum(r['components_wall_ms'].values())
    assert not any(k.startswith('_') for k in r)


def test_disabled_recorder_has_no_timing_or_sync_side_effects():
    clock=Clock();rec=PhaseRecorder(FakeCuda(clock),clock)
    rec.wall('model',lambda:clock.advance(.002));rec.device('score',lambda:clock.advance(.001))
    assert clock()==pytest.approx(.003) and rec.rows==[]
