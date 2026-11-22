"""GPU-only D2 worker. Adapts sampling/observability in memory; upstream sources stay pinned."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qspec.generation import atomic_json, split_token_counts
from qspec.grade import grade_answer
from qspec.sparsespec_build import assert_compute_node, assert_cuda_major, source_revisions
from qspec.sparsespec_check import MODEL, fingerprint
from qspec.data import load_tokenizer


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan', type=Path, required=True)
    ap.add_argument('--unit', required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    assert_compute_node()
    plan = json.loads(args.plan.read_text())
    if plan['fingerprint'] != fingerprint({k:v for k,v in plan.items() if k != 'fingerprint'}):
        raise ValueError('Plan fingerprint is corrupt')
    cfg = plan['config']; unit = next(u for u in plan['units'] if u['name'] == args.unit)
    project = Path(__file__).resolve().parents[2]
    if source_revisions(project/'code/third_party') != cfg['source_revisions']:
        raise ValueError('Source revision changed')
    import torch
    import os
    assert_cuda_major(torch.version.cuda, Path(os.environ['CUDA_HOME']))
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8,0):
        raise RuntimeError('D2 requires an allocated A100')
    import flashinfer
    if not Path(flashinfer.__file__).resolve().is_relative_to(project/'code/third_party/flashinfer-ai'):
        raise RuntimeError('D2 needs the D1 custom FlashInfer installation')
    from qspec.spec import warp_probs
    import serve.run as native
    from serve.request.request import Request
    from serve.sampling.sampler import Sampler
    from serve.scheduler.scheduler import BaseScheduler
    from serve.scheduler.spec_scheduler import SpecScheduler
    tokenizer = load_tokenizer(MODEL)
    eos = set(cfg['eos_ids'])
    temperature = 0.0 if unit['suite'] == 'greedy' else cfg['temperature']

    def sampler_forward(self, logits, sampling_metadata, clip_length):
        if self.tp_ranks != 1: raise ValueError('D2 sampling adapter supports TP=1')
        probs = warp_probs(logits[:clip_length],
                           temperature=0.0 if sampling_metadata.is_greedy_sampling else sampling_metadata.temperature,
                           top_k=cfg['top_k'], top_p=cfg['top_p'])
        if sampling_metadata.is_greedy_sampling:
            tokens = probs.argmax(-1)
        else:
            noise = torch.empty_like(probs).exponential_()
            tokens = (probs/noise).argmax(-1)
        return tokens, probs
    Sampler.forward = sampler_forward
    original_seed = native.setup_seed
    native.setup_seed = lambda ignored: original_seed(unit['seed'])
    rounds = []
    original_verify = SpecScheduler.verify_outputs

    def verify(self, request, output_token_ids, **kwargs):
        if hasattr(request,'qspec_input'):
            from qspec.sparsespec_check import round_accounting
            row = round_accounting(proposed=request.len_draft_probs, output=output_token_ids,
                    prefix_length=len(request.token_ids)-request.len_draft_probs,
                    prompt_length=request.len_input, cap=cfg['cap'], eos_ids=eos,
                    after_terminal=getattr(request,'qspec_terminal',False))
            row.update(problem_id=request.qspec_input['problem_id'], dataset=request.qspec_input['dataset'],
                       mode=unit['mode'], suite=unit['suite'], k=cfg['k'], budget=cfg['budget'],
                       round_idx=getattr(request,'qspec_round',0))
            request.qspec_round = row['round_idx']+1
            if row['terminal_reason'] in ('eos','cap'):
                request.qspec_terminal = True
            if row['terminal_reason'] == 'eos': request.qspec_seen_eos = True
            rounds.append(row)
        return original_verify(self,request,output_token_ids,**kwargs)
    SpecScheduler.verify_outputs = verify

    # Observe the native EOS-strip behavior without changing its return value or tokens.
    def instrument_completion(cls):
        original = cls.is_request_complete
        def complete(self, request, *a, **kw):
            before = list(request.token_ids[request.len_input:])
            result = original(self,request,*a,**kw)
            if result and hasattr(request,'qspec_input'):
                request.qspec_seen_eos = getattr(request,'qspec_seen_eos',False) or any(x in eos for x in before[:cfg['cap']])
                request.qspec_eos_tokens_removed = len(before)-(len(request.token_ids)-request.len_input)
            return result
        cls.is_request_complete = complete
    # Spec overrides Base; capture its original before wrapping Base.
    instrument_completion(SpecScheduler); instrument_completion(BaseScheduler)
    phase = dict(measured=False, peak_active=0)
    original_admit = BaseScheduler.admit_requests
    def admit(self,*a,**kw):
        result = original_admit(self,*a,**kw)
        if phase['measured']:
            phase['peak_active'] = max(phase['peak_active'],len(self.active_requests))
        return result
    BaseScheduler.admit_requests = admit
    metrics = {}
    name = 'run_base_scheduler' if unit['mode'] == 'full' else 'run_spec_scheduler'
    original_run = getattr(native,name)
    def timed_run(model,kv_pool,reqs,**kw):
        # Oracle admission never silently shrinks the requested batch for insufficient KV.
        required = sum(sorted((r.len_oracle_ctx for r in reqs),reverse=True)[:cfg['batch']])
        if kv_pool.capacity*kv_pool.page_size <= required:
            raise RuntimeError(f'Insufficient KV capacity for batch {cfg["batch"]}: need >{required}')
        warm = [Request(r.qspec_input['prompt_token_ids'],min(32,cfg['cap'])) for r in reqs]
        original_run(model,kv_pool,warm,**kw)
        torch.cuda.synchronize()
        original_seed(unit['seed'])
        torch.cuda.reset_peak_memory_stats()
        phase['measured'] = True
        start = time.perf_counter()
        result = original_run(model,kv_pool,reqs,**kw)
        torch.cuda.synchronize()
        metrics.update(engine_seconds=time.perf_counter()-start, peak_active=phase['peak_active'],
                       peak_cuda_bytes=torch.cuda.max_memory_allocated())
        return result
    setattr(native,name,timed_run)
    reqs = []
    for item in unit['inputs']:
        request = Request(item['prompt_token_ids'],cfg['cap'])
        request.qspec_input = item
        reqs.append(request)
    references = list(reqs)
    start = time.perf_counter()
    outputs = native.run_inference(reqs, model_name=MODEL, max_batch_size=cfg['batch'], tp_ranks=1,
        mem_fraction=.85, cuda_graph=cfg['cuda_graph'], async_cpu=False, kv_cache=unit['mode'],
        admit_policy='oracle', batch_policy='greedy', chunk_size=256,
        clip_length=max(len(x['prompt_token_ids']) for x in unit['inputs'])+cfg['cap'],
        dtype='bfloat16', spec_stride=cfg['k'], budget_ratio=cfg['budget'], num_min_budget=cfg['min_budget'],
        temperature=temperature, result_dir=None)
    metrics.update(process_inference_seconds=time.perf_counter()-start,
                   suite=unit['suite'], mode=unit['mode'], batch=cfg['batch'], warmup_tokens=min(32,cfg['cap']))
    by_id = {x['id']:x for x in outputs}
    if set(by_id) != set(range(len(references))): raise RuntimeError('Missing/duplicate native result IDs')
    records = []
    for i,request in enumerate(references):
        item = request.qspec_input; raw = by_id[i]['output_token_ids']
        # Keep native raw output alongside capped accounting, even for over-cap or stripped EOS.
        ids = raw[:cfg['cap']]
        finished = getattr(request,'qspec_seen_eos',False) or any(t in eos for t in ids)
        if not finished and len(ids) < cfg['cap']:
            raise RuntimeError('Native request stopped below cap without observed EOS')
        truncated = not finished
        text = tokenizer.decode(ids,skip_special_tokens=False)
        grade = grade_answer(item['gold'],text,truncated=truncated)
        thinking,answer = split_token_counts(ids,tokenizer.encode('</think>',add_special_tokens=False))
        records.append(dict(problem_id=item['problem_id'],dataset=item['dataset'],suite=unit['suite'], mode=unit['mode'],
            prompt_token_ids=item['prompt_token_ids'],raw_output_token_ids=raw,
            accounting_output_token_ids=ids,total_tokens=len(ids),think_tokens=thinking,answer_tokens=answer,
            truncated=truncated,finished=finished,correct=grade.correct,extracted_answer=grade.extracted_answer,
            native_over_cap=len(raw)>cfg['cap'],native_eos_tokens_removed=getattr(request,'qspec_eos_tokens_removed',0),
            wall_time_s=metrics['engine_seconds']/len(references)))
    args.out.mkdir(parents=True,exist_ok=True)
    atomic_json(args.out/'result.json',dict(fingerprint=plan['fingerprint'],unit=unit,configuration=cfg,
        runtime=dict(torch=torch.__version__,flashinfer=flashinfer.__version__,gpu=torch.cuda.get_device_name(),
                     transformers=importlib.metadata.version('transformers')),
        records=records,rounds=rounds,timing=metrics,
        limitations=['Raw native outputs retained; native EOS stripping can fail strict parity',
                     'Sampled length accounting caps native returned tokens; stripped EOS markers are absent',
                     'Per-round CPU instrumentation included in both reported native workload timings',
                     'No cross-engine throughput claim; sampler adapter is PyTorch, native scheduler/attention unchanged']))

if __name__ == '__main__': main()
