"""Count exact same-seed trajectories and round decisions between timing runs."""
import argparse
from collections import defaultdict
import hashlib
from itertools import zip_longest
import json
from pathlib import Path


def rows(root, name):
    with (root / name).open() as stream:
        for line in stream:
            yield json.loads(line)


def compare(reference, candidate):
    results = [json.loads((root / 'result.json').read_text()) for root in (reference, candidate)]
    for key in ('unit', 'target_weight_content_fingerprint', 'kv_capacity', 'charged_resources', 'gpu_total_bytes'):
        if results[0][key] != results[1][key]:
            raise ValueError(f'Unmatched {key}')
    for key in ('model_revision', 'sampling', 'workload_fingerprint', 'diagnostic_cap', 'overlay_identity'):
        if results[0]['configuration'][key] != results[1]['configuration'][key]:
            raise ValueError(f'Unmatched {key}')
    records = [{row['entry']['observation_id']: row for row in rows(root, 'records.jsonl')
                if row['entry']['scored']} for root in (reference, candidate)]
    hashes = []
    for root, result in zip((reference, candidate), results):
        digest = hashlib.sha256((root/'records.jsonl').read_bytes()).hexdigest()
        if digest != result['records_sha256']:
            raise ValueError('Changed record contents')
        hashes.append(digest)
    if not (len(records[0]) == 60 and records[0].keys() == records[1].keys()):
        raise ValueError('Unmatched scored cohort')
    ledgers = []
    for root in (reference, candidate):
        ledger = defaultdict(list)
        for event in rows(root, 'rounds.jsonl'):
            ledger[event['observation_id']].append(event)
        ledgers.append(ledger)
    matched, matched_rounds = 0, 0
    for ident, first in records[0].items():
        second = records[1][ident]
        first_entry = {key: value for key, value in first['entry'].items() if key != 'slot'}
        second_entry = {key: value for key, value in second['entry'].items() if key != 'slot'}
        if first_entry != second_entry:
            raise ValueError('Scored input or seed changed')
        matched += first['output_ids'] == second['output_ids'] and first['finish_reason'] == second['finish_reason']
        matched_rounds += ledgers[0][ident] == ledgers[1][ident]
    def schedule(root):
        for row in rows(root, 'iterations.jsonl'):
            yield row['phase'], row['batch'], row['contexts']
    same_schedule = all(first == second for first, second in zip_longest(schedule(reference), schedule(candidate)))
    return dict(reference=str(reference), candidate=str(candidate), scored=60,
                identical_full_record_file=hashes[0] == hashes[1], identical_phase_context_schedule=same_schedule,
                identical_completions=matched, identical_round_ledgers=matched_rounds if results[0]['round_count'] else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate)))
