"""Approved, separately named same-engine preservation policy. Bounds are immutable v1."""
from __future__ import annotations
import hashlib
import json

POLICY=dict(name='NATIVE_FULL_PREFIX_TV_V1',version=1,description='same-engine preservation',
    total_variation=.02,max_probability_error=.01,batch=8,prefill_chunk=32,target_decode_queries_per_request=1,
    precision='Native original BF16 target weights/activations/KV, full attention, TP1',
    history='Fresh target-only KV at the start of each reference block; then teacher-force each emitted integer prefix incrementally',
    packing='Sort observation IDs lexically, pack blocks of8, preserve that row order throughout; final block repeats its last observation in unscored padding rows',
    prefill='Chunk each prompt except its final token by at most32; pause ready rows; join all8 final prompt tokens in the first single-token target decode',
    continuation='Feed recorded output token j after scoring its prediction; completed rows feed token0 until the longest row ends, and their extra rows are not scored',
    execution='Same native target graph wrapper/banks as the source run, max padded ratio1; prefill may use eager fallback; every scored target decode has8 query rows',
    coverage='Every emitted token, including EOS/correction/bonus and censored filler prefixes; no missing rows, near-tie exemptions or percentile waivers',
    baseline='Full baseline is mandatory. A baseline failure is reported as engine execution/query-shape sensitivity and blocks a preservation PASS; no automatic adjustment',
    hf_reference='Run and retain the separate HF gate alongside this result; its existing FAIL is not replaced',
    reporting='Summaries say same-engine preservation; this is not an independent HF target-law certificate')


def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def blocks(records):
    ordered=sorted(records,key=lambda r:r['entry']['observation_id'])
    if not ordered or len({r['entry']['observation_id'] for r in ordered})!=len(ordered):raise ValueError('Nonempty unique observation records required')
    for start in range(0,len(ordered),POLICY['batch']):
        group=ordered[start:start+POLICY['batch']];real=len(group)
        yield group+[group[-1]]*(POLICY['batch']-real),real
