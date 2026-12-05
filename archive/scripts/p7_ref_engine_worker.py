"""P7-ref engine child (SparseSpec environment, GPU): teacher-forced scoring by the unmodified upstream engine.

The base model of the pinned upstream tree is run through its own scheduler metadata, paged KV cache, RoPE and attention kernels
in the requested dtype, on fixed token sequences, in several call shapes. Logits are compared in-process with stored references.
Diagnostic only; no sampling, no speculative path, no gate.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT
from qspec.sparsespec_build import assert_compute_node


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hf', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--dtype', choices=['bfloat16', 'float32'], required=True); p.add_argument('--graph', type=int, default=0)
    p.add_argument('--variants', default='p32c1,b8,b8rev,p1c1,c32,c64,full'); p.add_argument('--sets', default='S,L')
    p.add_argument('--attn', choices=['kernel', 'ref', 'check'], default='kernel')
    p.add_argument('--save-engine', type=int, default=0); p.add_argument('--load-engine', type=Path, default=None)
    p.add_argument('--model', default=None); p.add_argument('--mem-fraction', type=float, default=.5)
    a = p.parse_args(); assert_compute_node()
    import torch
    if a.dtype == 'float32':
        # The pinned FlashInfer fork has float kernels templates but no float32 entry in its JIT name tables.
        # Added here at run time only (new JIT module names; the checkout and the existing bf16 modules are untouched).
        from flashinfer.jit import utils as jit_utils
        jit_utils.dtype_map.setdefault(torch.float32, 'float'); jit_utils.filename_safe_dtype_map.setdefault(torch.float32, 'f32')
    import flashinfer
    if Path(flashinfer.__file__).resolve().parents[1] != (PROJECT / 'code/third_party/flashinfer-ai').resolve():
        raise RuntimeError('Expected the pinned FlashInfer fork, got ' + flashinfer.__file__)
    import serve.run as native
    from serve.request.request import Request
    from serve.scheduler.scheduler import BaseScheduler
    from qspec_archive import p7_ref as P
    if Path(native.__file__).resolve().parents[1] != (PROJECT / 'code/third_party/SparseSpec').resolve():
        raise RuntimeError('Expected the unmodified upstream serve package')
    hf = a.hf.resolve(); out = a.out.resolve(); out.mkdir(parents=True, exist_ok=True); t0 = time.monotonic()
    def log(*x): print(f'[{time.monotonic()-t0:7.1f}s]', *x, flush=True)
    sets = {n: json.loads((hf / f'set_{n}.json').read_text()) for n in a.sets.split(',')}
    wanted = a.variants.split(','); state = {}

    def run(model, pool, reqs, **kwargs):
        cfg = model.config if hasattr(model, 'config') else model.model.config
        vocab = cfg.vocab_size; dev = 'cuda'
        state['config'] = dict(norm_eps=float(cfg.norm_eps), rope_base=float(cfg.rope_base), scaling_factor=float(cfg.scaling_factor),
                               num_layers=int(cfg.num_layers), head_dim=int(cfg.head_dim), param_dtype=str(next(model.model.parameters()).dtype)
                               if hasattr(model, 'model') else None, pool_dtype=str(pool._physical_mem_gpu.dtype),
                               captured_bsz=None if getattr(model, 'captured_bsz', None) is None else [int(x) for x in model.captured_bsz])
        log('engine', state['config'], 'pool capacity', pool.capacity)
        refs = {n: {r: P.RefStore(hf / f'ref_{n}_{r}.npy', seqs, vocab) for r in ('r64', 'hf_bf16_c64_sdpa')} for n, seqs in sets.items()}
        rec = P.Recorder(out, sets); kept = {}; executors = {}
        if a.load_engine is not None:      # logits of another engine run (e.g. eager) as extra references on set S
            for r in ('engine_eager_p32c1', 'engine_eager_b8'):
                refs['S'][r] = P.RefStore(a.load_engine.resolve() / f'ref_S_{r}.npy', sets['S'], vocab)
        saved = {n: P.RefStore(out / f'ref_S_engine_eager_{n}.npy', sets['S'], vocab, 'w+') for n in ('p32c1', 'b8')} if a.save_engine else {}
        Hq, Hkv, D = pool.num_qo_heads, pool.num_kv_heads, pool.head_dim; kernel_attn = pool.batch_attn_fwd
        check = dict(max_err=torch.zeros((), dtype=torch.float64, device=dev), max_err_b=torch.zeros((), dtype=torch.float64, device=dev), sum_err=torch.zeros((), dtype=torch.float64, device=dev), count=0,
                     wrong={k: [torch.zeros((), dtype=torch.float64, device=dev) for _ in range(2)] for k in ('no_self', 'one_future', 'no_oldest')})

        def reference_attention(q, layer, ct, wrong=None, mag=None):
            """Plain attention over the engine's paged KV pool, addressed by the metadata the engine wrote for this call."""
            meta = pool.attn_metadata; B = meta['batch_size_host']
            qp = meta['qo_indptr'][:B + 1].tolist(); kp = meta['kv_indptr'][:B + 1].tolist(); mem = pool._physical_mem_gpu[layer]
            res = torch.empty(q.shape, dtype=ct, device=q.device); valid = torch.ones(q.shape[0], dtype=torch.bool, device=q.device)
            for n in range(B):
                idx = meta['kv_indices'][kp[n]:kp[n + 1]].long(); L = idx.numel(); m = qp[n + 1] - qp[n]
                K = mem[idx, 0, 0].to(ct); V = mem[idx, 1, 0].to(ct); Q = q[qp[n]:qp[n + 1]].to(ct).view(m, Hkv, Hq // Hkv, D)
                scores = torch.einsum('mhgd,lhd->hgml', Q, K) / (D ** .5)
                key = torch.arange(L, device=q.device)[None, :]; qpos = (L - m + torch.arange(m, device=q.device))[:, None]
                hide = key > qpos
                if wrong == 'no_self': hide = key >= qpos; valid[qp[n]:qp[n + 1]] = qpos[:, 0] > 0
                elif wrong == 'one_future': hide = key > qpos + 1; valid[qp[n]:qp[n + 1]] = qpos[:, 0] < L - 1
                elif wrong == 'no_oldest': hide = hide | (key == 0); valid[qp[n]:qp[n + 1]] = qpos[:, 0] > 0
                hide = hide & ~((~hide).sum(-1, keepdim=True) == 0)      # never an empty row (those rows are flagged invalid)
                w = scores.masked_fill(hide, float('-inf')).softmax(-1)
                res[qp[n]:qp[n + 1]] = torch.einsum('hgml,lhd->mhgd', w, V).reshape(m, Hq, D)
                if mag is not None: mag[qp[n]:qp[n + 1]] = torch.einsum('hgml,lhd->mhgd', w, V.abs()).reshape(m, Hq, D).amax(-1)
            return res, valid

        if a.attn == 'ref':
            for wrappers in pool._wrappers: wrappers[0].plan = lambda *x, **k: None
            pool.batch_attn_fwd = lambda q, layer_idx: reference_attention(q, layer_idx, q.dtype)[0]
        elif a.attn == 'check':
            def checked(q, layer_idx):
                y = kernel_attn(q, layer_idx); mag = torch.empty(q.shape[:2], dtype=torch.float64, device=q.device)
                ref, _ = reference_attention(q, layer_idx, torch.float64, mag=mag)
                check['max_err_b'] = torch.maximum(check['max_err_b'], ((y.to(torch.float64) - ref).abs().amax(-1) / mag.clamp_min(1e-30)).max())
                scale = ref.abs().amax(-1).clamp_min(1e-30); err = (y.to(torch.float64) - ref).abs().amax(-1) / scale
                check['max_err'] = torch.maximum(check['max_err'], err.max()); check['sum_err'] += err.sum(); check['count'] += err.numel()
                near = (y.to(torch.float64) - ref).norm(dim=-1)
                for k, acc in check['wrong'].items():
                    bad, valid = reference_attention(q, layer_idx, torch.float64, k)
                    sel = ((bad - ref).abs().amax(-1) / scale > 2 ** -5) & valid[:, None]
                    acc[0] += sel.sum(); acc[1] += (sel & (near < (y.to(torch.float64) - bad).norm(dim=-1))).sum()
                return y
            pool.batch_attn_fwd = checked

        def score(group, prefill, first_chunk):
            """group: sequences scored together. prefill(s) = number of leading tokens present before the first call;
            they are cached with calls of at most first_chunk tokens; the remaining tokens are then fed one per call."""
            sched = BaseScheduler(pool, model, **dict(kwargs, async_cpu=False)); sched.is_request_complete = lambda *x, **k: False
            tokens = [s['prompt'] + s['output'][:-1] for s in group]; first = [len(s['prompt']) - 1 for s in group]
            logits_dtype = None; buf = [None] * len(group); requests = []
            for t, s in zip(tokens, group):
                r = Request(t[:prefill(s)], None); r.attach_kv_pool(pool); requests.append(r)
            def forward(chunk):
                nonlocal logits_dtype
                live = [i for i, r in enumerate(requests) if r.len_kv_cache < r.len_token_ids]
                sched.active_requests = [requests[i] for i in live]; sched._args['chunk_size'] = chunk
                meta, tensors = sched.prepare_forward_inputs()
                model.register_input(**tensors); logits = model(**tensors)
                M = len(meta['token_ids']); key = 'eager'
                if getattr(model, 'captured_bsz', None) is not None:
                    import numpy as np
                    j = int(np.searchsorted(model.captured_bsz, M, side='left'))
                    if j < len(model.captured_bsz) and abs((M - model.captured_bsz[j]) / M) < model.max_padded_ratio: key = 'graph'
                executors[key] = executors.get(key, 0) + 1
                for n, i in enumerate(live):
                    lo, hi, pos = meta['token_indptr'][n], meta['token_indptr'][n + 1], meta['pos_offsets'][n]
                    start = max(first[i] - pos, 0)
                    if lo + start < hi:
                        if buf[i] is None: buf[i] = torch.empty((len(group[i]['output']), vocab), dtype=logits.dtype, device=dev)
                        buf[i][pos + start - first[i]:pos + (hi - lo) - first[i]] = logits[lo + start:hi]
                pool.step()
            while any(r.len_kv_cache < r.len_token_ids for r in requests): forward(first_chunk)
            done = [prefill(s) for s in group]
            while any(d < len(t) for d, t in zip(done, tokens)):
                for i, r in enumerate(requests):
                    if done[i] < len(tokens[i]): r.token_ids.append(tokens[i][done[i]]); done[i] += 1
                forward(1)
            for r, t in zip(requests, tokens):
                if r.len_kv_cache != len(t): raise ValueError('Teacher-forced coverage differs')
            for r in requests: r.retire()
            pool.step(); torch.cuda.synchronize()
            if pool.num_free_pages != pool.capacity: raise ValueError('KV pages retained after a scoring group')
            return buf

        # ---- other FlashInfer ops: torch equivalents (float32 fallback when a kernel is 16-bit only; float64 reference in check mode)
        import flashinfer, flashinfer.norm, flashinfer.activation
        import torch.nn.functional as F
        replaced = {}; opacc = {}
        def t_rmsnorm(x, w, eps, ct):
            y = x.to(ct); return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * w.to(ct)
        def t_silu_mul(x, ct):
            y = x.to(ct); d = y.shape[-1] // 2; return F.silu(y[..., :d]) * y[..., d:]
        def t_rope(x, indptr, offsets, theta, scale, ct):
            ptr = indptr.tolist(); half = x.shape[-1] // 2
            pos = torch.cat([offsets[n].to(torch.float64) + torch.arange(ptr[n + 1] - ptr[n], dtype=torch.float64, device=x.device) for n in range(len(ptr) - 1)])
            inv = float(theta) ** (-torch.arange(half, dtype=torch.float64, device=x.device) / half)
            ang = (pos[:, None] * inv[None, :] / float(scale))[:, None, :]; y = x.to(torch.float64); x1, x2 = y[..., :half], y[..., half:]
            return torch.cat([x1 * ang.cos() - x2 * ang.sin(), x2 * ang.cos() + x1 * ang.sin()], -1).to(ct)
        def t_append(append_key, append_value, batch_indices, positions, paged_kv_cache, kv_indices, kv_indptr, **_):
            page = kv_indices[kv_indptr[batch_indices.long()].long() + positions.long()].long()
            return page
        def note(name, y, ref):
            err = (y.to(torch.float64) - ref).abs().amax(-1) / ref.abs().amax(-1).clamp_min(1e-30)
            acc = opacc.setdefault(name, [torch.zeros((), dtype=torch.float64, device=dev), torch.zeros((), dtype=torch.float64, device=dev), 0])
            acc[0] = torch.maximum(acc[0], err.max()); acc[1] += err.sum(); acc[2] += err.numel()
        def op_stats():
            return {k: (dict(mismatching_elements=int(v[0]), elements=int(v[2])) if k == 'kv_append' else
                        dict(vectors=int(v[2]), max_normalized_error=float(v[0]), mean_normalized_error=float(v[1]) / max(v[2], 1), bound=2 ** -6)) for k, v in opacc.items()}
        def install(module, attr, name, torch_call, inplace=None):
            kernel = getattr(module, attr); state_ = dict(use_torch=False)
            def op(*args, **kw):
                if a.attn == 'ref':
                    if not state_['use_torch']:
                        try: return kernel(*args, **kw)
                        except RuntimeError as e:
                            state_['use_torch'] = True; replaced[name] = str(e).splitlines()[0][:160]
                    return torch_call(None, *args, **kw)
                if a.attn == 'check': return torch_call(kernel, *args, **kw)
                return kernel(*args, **kw)
            setattr(module, attr, op)
        def rms_call(name):
            def call(kernel, x, w, eps=1e-6, *rest, **kw):
                if kernel is None: return t_rmsnorm(x, w, eps, x.dtype)
                y = kernel(x, w, eps, *rest, **kw); note(name, y, t_rmsnorm(x, w, eps, torch.float64)); return y
            return call
        def silu_call(kernel, x, *rest, **kw):
            if kernel is None: return t_silu_mul(x, x.dtype)
            y = kernel(x, *rest, **kw); note('silu_and_mul', y, t_silu_mul(x, torch.float64)); return y
        def rope_call(kernel, q, k, indptr, offsets, batch_size, rotary_dim=None, interleave=False, rope_scale=1, rope_theta=1e4):
            if interleave or rotary_dim is not None: raise ValueError('Unexpected RoPE mode')
            if kernel is None:
                q.copy_(t_rope(q, indptr, offsets, rope_theta, rope_scale, q.dtype)); k.copy_(t_rope(k, indptr, offsets, rope_theta, rope_scale, k.dtype)); return None
            rq = t_rope(q, indptr, offsets, rope_theta, rope_scale, torch.float64); rk = t_rope(k, indptr, offsets, rope_theta, rope_scale, torch.float64)
            kernel(q=q, k=k, indptr=indptr, offsets=offsets, batch_size=batch_size, interleave=interleave, rope_scale=rope_scale, rope_theta=rope_theta)
            note('rope_q', q, rq); note('rope_k', k, rk); return None
        def append_call(kernel, **kw):
            page = t_append(**kw); cache = kw['paged_kv_cache']
            if kernel is None:
                cache[page, 0, 0] = kw['append_key']; cache[page, 1, 0] = kw['append_value']; return None
            kernel(**kw)
            acc = opacc.setdefault('kv_append', [torch.zeros((), dtype=torch.float64, device=dev), None, 0])
            acc[0] += (cache[page, 0, 0] != kw['append_key']).sum() + (cache[page, 1, 0] != kw['append_value']).sum(); acc[2] += 2 * kw['append_key'].numel()
            return None
        if a.attn in ('ref', 'check'):
            install(flashinfer.norm, 'rmsnorm', 'rmsnorm', rms_call('rmsnorm')); install(flashinfer.norm, 'qk_rmsnorm', 'qk_rmsnorm', rms_call('qk_rmsnorm'))
            install(flashinfer.activation, 'silu_and_mul', 'silu_and_mul', silu_call)
            install(flashinfer, 'apply_rope_persistent_in_place', 'rope', rope_call); install(flashinfer, 'append_paged_kv_cache_graph', 'kv_append', append_call)

        whole = lambda s: len(s['prompt']) + len(s['output']) - 1
        prompt_only = lambda s: len(s['prompt']) - 1
        plans = dict(full=(1, whole, 1 << 20), c64=(1, whole, 64), c32=(1, whole, 32),
                     p32c1=(1, prompt_only, 32), p1c1=(1, prompt_only, 1), b8=(8, prompt_only, 32), b8rev=(8, prompt_only, 32))
        for set_name, seqs in sets.items():
            for name in wanted:
                batch, prefill, chunk = plans[name]; order = list(range(len(seqs)))
                if name == 'b8rev': order = order[::-1]
                for start in range(0, len(order), batch):
                    idx = order[start:start + batch]
                    for i, logits in zip(idx, score([seqs[i] for i in idx], prefill, chunk)):
                        s = seqs[i]
                        for ref_name, store in refs[set_name].items():
                            rec.add(set_name, name, ref_name, i, P.row_metrics(logits, store.get(i, dev), s['output']))
                        for other in ('p32c1', 'b8'):                # engine-vs-engine, one factor at a time
                            if other != name and (set_name, other, i) in kept:
                                rec.add(set_name, name, 'engine_' + other, i, P.row_metrics(logits, kept[set_name, other, i], s['output']))
                        if name in ('p32c1', 'b8') and set_name == 'S': kept[set_name, name, i] = logits
                        if name in saved and set_name == 'S': saved[name].put(i, logits)
                        del logits
                log('variant', set_name, name, 'done', executors)
        for store in saved.values(): store.data.flush()
        kernel_check = None
        if a.attn == 'check':
            kernel_check = dict(cases=int(check['count']), max_normalized_error=float(check['max_err']), max_error_over_no_cancellation_scale=float(check['max_err_b']), ops=op_stats(), mean_normalized_error=float(check['sum_err']) / max(check['count'], 1),
                                bound=2 ** -6, wrong_masks={k: dict(distinguishable_cases=int(v[0]), kernel_closer_to_correct=int(v[1]),
                                fraction=(float(v[1]) / float(v[0]) if float(v[0]) else None)) for k, v in check['wrong'].items()})
            log('kernel check', kernel_check)
        if replaced: log('ops replaced by torch equivalents', replaced)
        rec.finish(dict(attention=a.attn, kernel_check=kernel_check, replaced_ops=replaced, engine=state['config'], dtype=a.dtype, graph=bool(a.graph), executors=executors, seconds=time.monotonic() - t0,
                        torch=torch.__version__, scope='DIAGNOSTIC_ONLY; upstream engine base path, teacher-forced'))
        (out / 'DONE').write_text('Engine side complete.\n'); state['done'] = True
        return []

    native.run_base_scheduler = run
    try:
        native.run_inference([], model_name=a.model or P.MODEL, max_batch_size=8, tp_ranks=1, mem_fraction=a.mem_fraction, cuda_graph=bool(a.graph),
                             async_cpu=False, kv_cache='full', admit_policy='naive', batch_policy='naive', chunk_size=32, clip_length=16651,
                             dtype=a.dtype, temperature=.6, result_dir=None)
    except ZeroDivisionError:
        if not state.get('done'): raise      # upstream throughput table divides by the (empty) request list after our work is done


if __name__ == '__main__':
    main()
