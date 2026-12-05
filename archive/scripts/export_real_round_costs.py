"""Join aligned speculative round outcomes to batch phase wall times by slot and KV extent."""
import argparse
import csv
import gzip
import json
from pathlib import Path


def export(unit, destination):
    result=json.loads((unit/'result.json').read_text())
    geometry=result['unit']
    batch,k=geometry['batch'],geometry['k']
    if result['status']!='measured' or result['configuration']['timing_only'] or geometry['mode']!='pillar':
        raise ValueError('Expected a measured instrumented speculative arm')
    entries={}
    with (unit/'records.jsonl').open() as records:
        for line in records:
            e=json.loads(line)['entry']
            entries[e['observation_id']]=(e['slot'],e['problem_id'],e['scored'],len(e['prompt_token_ids']))
    draft_cols=[f'batch_draft_{i+1}_ms' for i in range(k)]
    policy_cols=(['round_index','draft_budget_ratio','next_budget_ratio','next_loading_tokens','next_selected_tokens']
                 if result['configuration'].get('budget_policy') else [])
    header=['batch_round','slot','observation_id','problem_id','scored','before_output','prefix_kv_tokens',
            'proposed','accepted','appended','first_reject','terminal',*draft_cols,'batch_verify_ms','batch_bookkeeping_ms',*policy_cols]
    temporary=destination.with_suffix('.tmp')
    phases=['draft']*k+['verify','stall']
    pending=[];groups=0
    with (unit/'iterations.jsonl').open() as iterations,(unit/'rounds.jsonl').open() as events,gzip.open(temporary,'wt',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(header)
        for line in iterations:
            step=json.loads(line)
            if step['phase']=='prefill' and not pending:continue
            if step['phase']!=phases[len(pending)] or step['batch']!=batch:
                raise ValueError(f'Unexpected phase in round {groups}: {step["phase"]}')
            pending.append(step)
            if len(pending)!=len(phases):continue
            times=[r['wall_seconds']*1000 for r in pending]
            for slot in range(batch):
                event=json.loads(next(events))
                ident=event['observation_id']
                recorded_slot,problem,scored,prompt=entries[ident]
                prefix=pending[0]['contexts'][slot]
                if (recorded_slot!=slot or event['proposed']!=k or prefix!=prompt+event['before_output']-1
                    or event['kv_before']!=step['contexts'][slot] or event['kv_before']!=prefix+k+1):
                    raise ValueError(f'Round {groups}, slot {slot}: inconsistent row identity or context')
                writer.writerow([groups,slot,ident,problem,int(scored),event['before_output'],prefix,k,event['accepted'],
                                 event['appended'],event['first_reject'],event['terminal'],*times,*[event[col] for col in policy_cols]])
            groups+=1
            pending=[]
        if pending or next(events,None) is not None or groups*batch!=result['round_count']:
            raise ValueError('Incomplete phase/round ledger')
    temporary.replace(destination)
    return groups*batch


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('unit',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    print(export(args.unit,args.destination))
