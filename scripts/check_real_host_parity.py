"""The same strict seeded replay, allowing only the approved host-path labels."""
import argparse,json,sys
from pathlib import Path
from types import FunctionType
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import check_real_modes_parity as original
from qspec.generation import atomic_json


def compare(reference,candidate):
    r=json.loads((candidate/'result.json').read_text());cfg=r['configuration']
    if cfg.get('host_fastpath')!='host_metadata_and_bounded_collection_v1':raise ValueError('Unknown host-path candidate')
    if type(cfg.get('audit_host_plan')) is not bool:raise ValueError('Unspecified host-plan audit mode')
    # No token, round, finish, phase, context, resource or provenance rule changes.
    namespace=dict(original.compare.__globals__,IGNORE_CONFIG=original.IGNORE_CONFIG|{'host_fastpath','audit_host_plan'})
    strict=FunctionType(original.compare.__code__,namespace,original.compare.__name__)
    report=strict(reference,candidate);stats=r['host_fastpath']
    if stats['policy']!=cfg['host_fastpath'] or stats['audit']!=cfg['audit_host_plan'] or stats['plan_calls']<1:
        raise ValueError('Missing host planner execution evidence')
    expected=sum(row['phase']!='stall' for row in original.read_rows(candidate/'iterations.jsonl'))
    if stats['plan_calls']!=expected:raise ValueError('Host planner call count differs from model-forward steps')
    if cfg['audit_host_plan'] and stats['audited_calls']!=stats['plan_calls']:raise ValueError('Incomplete old/new planner audit')
    report['timing_candidate_eligible_after_replay'] &= not cfg['audit_host_plan']
    report['host_planner']=stats;report['scope']+=' Only host-path/audit labels differ; strict replay rules are unchanged.'
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--candidate',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    try:r=compare(a.reference,a.candidate)
    except (ValueError,KeyError) as exc:atomic_json(a.out,dict(status='FAIL',error=str(exc)));raise
    atomic_json(a.out,r);print(json.dumps(r))


if __name__=='__main__':main()
