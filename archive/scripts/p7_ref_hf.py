"""P7-ref HF side (GPU, hf environment): float64 reference, HF-vs-HF noise floor, reproduction of the failed HF gate.

Diagnostic only. Writes reference logits for the engine job and per-row metrics; changes no gate.
"""
from __future__ import annotations
import argparse, gc, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT
from qspec.sparsespec_build import assert_compute_node


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--long-prompts', type=int, default=8)
    p.add_argument('--long-tokens', type=int, default=1024); p.add_argument('--seed', type=int, default=20261129)
    p.add_argument('--limit', type=int, default=0, help='debug smoke only: use the first N answers of set S')
    a = p.parse_args(); assert_compute_node()
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from qspec.spec import warp_probs
    from qspec_archive import p7_ref as P
    out = (PROJECT / a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    snap = P.snapshot(PROJECT); dev = 'cuda'; t0 = time.monotonic(); notes = {}
    def log(*x): print(f'[{time.monotonic()-t0:7.1f}s]', *x, flush=True)
    def load(dtype, attn):
        return AutoModelForCausalLM.from_pretrained(str(snap), local_files_only=True, dtype=dtype, attn_implementation=attn).to(dev).eval()
    S = P.load_set_s(PROJECT)
    if a.limit: S = S[:a.limit]
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)

    # Chat-template round trip on the stored prompt ids (the gate and the engine both consumed these ids).
    bad = 0
    for s in S:
        text = tok.decode(s['prompt'])
        head, tail = '<|im_start|>user\n', '<|im_end|>\n<|im_start|>assistant\n'
        ok = text.startswith(head) and text.endswith(tail)
        if ok:
            again = tok.apply_chat_template([dict(role='user', content=text[len(head):-len(tail)])], tokenize=True, add_generation_prompt=True)
            again = again['input_ids'] if isinstance(again, dict) else list(again)
            ok = list(again) == s['prompt']
        bad += not ok
    notes['chat_template_roundtrip'] = dict(prompts=len(S), mismatching=bad)
    log('chat template', notes['chat_template_roundtrip'])

    # C2: project warp on the engine's own captured raw logits vs the engine's stored probabilities.
    cap = PROJECT / 'results/P2/target_gap_raw_r1/native/logits.npz'
    with np.load(cap) as z:
        keys = sorted(k[:-4] for k in z.files if k.endswith('_native_async_raw'))
        worst = 0.
        for k in keys:
            raw = torch.as_tensor(z[k + '_raw'], device=dev).to(torch.bfloat16); prob = torch.as_tensor(z[k + '_p'], device=dev)
            worst = max(worst, float((warp_probs(raw[None], **P.WARP)[0] - prob).abs().max()))
    notes['C2_sampler_warp'] = dict(rows=len(keys), max_abs_probability_difference=worst, bound=1e-5, met=worst <= 1e-5)
    log('C2', notes['C2_sampler_warp'])

    # Set L: long teacher-forcing sequences sampled by HF float32 with the project warp.
    model = load(torch.float32, 'sdpa'); vocab = model.config.vocab_size
    lpath = out / 'set_L.json'
    if lpath.exists():
        L = json.loads(lpath.read_text())
    else:
        L = []; gen = torch.Generator(device=dev); gen.manual_seed(a.seed)
        stop = {tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>')}
        with torch.inference_mode():
            for s in S[:a.long_prompts]:
                o = model(input_ids=torch.tensor([s['prompt']], device=dev), use_cache=True); past = o.past_key_values; ids = []
                for _ in range(a.long_tokens):
                    nxt = int(torch.multinomial(warp_probs(o.logits[:, -1], **P.WARP), 1, generator=gen))
                    ids.append(nxt)
                    if nxt in stop: break
                    o = model(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=past, use_cache=True); past = o.past_key_values
                L.append(dict(id=s['id'], prompt=s['prompt'], output=ids)); del past, o
        lpath.write_text(json.dumps(L) + '\n')
    (out / 'set_S.json').write_text(json.dumps([dict(id=s['id'], prompt=s['prompt'], output=s['output']) for s in S]) + '\n')
    sets = dict(S=S, L=L); log('set L lengths', [len(s['output']) for s in L])
    rec = P.Recorder(out, sets)

    def rows_full(m, s):
        ids = torch.tensor([s['prompt'] + s['output'][:-1]], device=dev)
        return m(input_ids=ids, use_cache=False).logits[0, len(s['prompt']) - 1:]
    def rows_inc(m, s, chunk):
        o = m(input_ids=torch.tensor([s['prompt']], device=dev), use_cache=True); past = o.past_key_values; parts = [o.logits[0, -1:]]
        t = s['output']
        for off in range(0, len(t) - 1, chunk):
            o = m(input_ids=torch.tensor([t[off:off + chunk][:len(t) - 1 - off]], device=dev), past_key_values=past, use_cache=True)
            past = o.past_key_values; parts.append(o.logits[0])
        return torch.cat(parts)
    def rows_pad8(m, seqs, start):
        group = seqs[start:start + 8]; full = [s['prompt'] + s['output'][:-1] for s in group]; width = max(map(len, full))
        pad = tok.pad_token_id if tok.pad_token_id is not None else 151643
        ids = torch.tensor([[pad] * (width - len(f)) + f for f in full], device=dev)
        mask = torch.tensor([[0] * (width - len(f)) + [1] * len(f) for f in full], device=dev)
        logits = m(input_ids=ids, attention_mask=mask, use_cache=False).logits
        return [logits[i, width - len(s['output']):] for i, s in enumerate(group)]

    refs = {}
    def compare(name, set_name, i, logits):
        s = sets[set_name][i]
        if logits.shape[0] != len(s['output']): raise ValueError('Row coverage differs')
        for ref_name, store in refs.get(set_name, {}).items():
            if ref_name != name: rec.add(set_name, name, ref_name, i, P.row_metrics(logits, store.get(i, dev), s['output']))
    def variant(m, name, how, save=None, only=('S', 'L')):
        with torch.inference_mode():
            for set_name in only:
                seqs = sets[set_name]
                store = P.RefStore(out / f'ref_{set_name}_{name}.npy', seqs, vocab, 'w+') if save and set_name in save else None
                if how == 'pad8':
                    for start in range(0, len(seqs), 8):
                        for j, logits in enumerate(rows_pad8(m, seqs, start)): compare(name, set_name, start + j, logits)
                else:
                    for i, s in enumerate(seqs):
                        logits = rows_full(m, s) if how == 'full' else rows_inc(m, s, how)
                        if store is not None: store.put(i, logits)
                        compare(name, set_name, i, logits); del logits
                if store is not None:
                    store.data.flush(); refs.setdefault(set_name, {})[name] = P.RefStore(out / f'ref_{set_name}_{name}.npy', seqs, vocab)
        log('variant', name, 'done')

    del model; gc.collect(); torch.cuda.empty_cache()
    model = load(torch.float64, 'eager'); variant(model, 'r64', 'full', save=('S', 'L')); del model; gc.collect(); torch.cuda.empty_cache()
    model = load(torch.float32, 'sdpa')
    variant(model, 'hf_f32_full_sdpa', 'full'); variant(model, 'hf_f32_c1_sdpa', 1); variant(model, 'hf_f32_pad8_sdpa', 'pad8')
    model.set_attn_implementation('eager'); variant(model, 'hf_f32_c64_eager', 64)
    del model; gc.collect(); torch.cuda.empty_cache()
    model = load(torch.bfloat16, 'sdpa')
    variant(model, 'hf_bf16_c64_sdpa', 64, save=('S', 'L'))      # the original gate's reference configuration
    variant(model, 'hf_bf16_c64_sdpa_repeat', 64); variant(model, 'hf_bf16_c1_sdpa', 1); variant(model, 'hf_bf16_full_sdpa', 'full')
    variant(model, 'hf_bf16_pad8_sdpa', 'pad8'); model.set_attn_implementation('eager'); variant(model, 'hf_bf16_c64_eager', 64)
    del model; gc.collect(); torch.cuda.empty_cache()

    # Stored production probabilities (the failed gate's engine side) against each stored reference, original rule.
    with torch.inference_mode():
        for ref_name, store in refs['S'].items():
            for i, s in enumerate(S):
                native = P.dense_support(s['support'], vocab, dev)
                m = P.prob_metrics(native, warp_probs(store.get(i, dev), **P.WARP))
                rec.add('S', 'production_stored', ref_name, i, {k: v.double().cpu().numpy() for k, v in m.items()})
    payload = rec.finish(dict(notes=notes, model_snapshot=snap.name, torch=torch.__version__, seconds=time.monotonic() - t0,
                              gpu=torch.cuda.get_device_name(0), scope='DIAGNOSTIC_ONLY; original HF gate remains FAIL'))
    g = payload['summary']['S/production_stored/vs_hf_bf16_c64_sdpa']
    log('C1 reproduce gate: failing rows', g['gate_fail_rows'], 'max TV', g['tvW']['max'])
    (out / 'DONE').write_text('HF side complete.\n')


if __name__ == '__main__':
    main()
