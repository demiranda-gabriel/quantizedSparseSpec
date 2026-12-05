"""P7-ref: teacher-forced reference comparison helpers (diagnostic; no gate tolerance is defined or changed here).

Every comparison is between two logit matrices [rows, vocab] computed on identical token prefixes.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from qspec.spec import warp_probs

WARP = dict(temperature=.6, top_k=20, top_p=.95)
GATE = dict(total_variation=.02, max_probability_error=.01)  # the original, unchanged bounds
MODEL = 'Qwen/Qwen3-1.7B'
SOURCE_RUN = 'results/P2/aligned_real_1p7b_smoke_p29_fix2'
METRICS = ('max_abs', 'crms', 'top20_cmax', 'tv1', 'tvT', 'tvW', 'maxpW', 'top1_diff', 'lpe_a', 'lpe_r')


def snapshot(project, model=MODEL):
    cache = Path(project) / 'hf_cache/hub' / ('models--' + model.replace('/', '--'))
    return cache / 'snapshots' / (cache / 'refs/main').read_text().strip()


def load_set_s(project):
    """The 64 base-arm answers of the failed HF gate, sorted by observation id."""
    path = Path(project) / SOURCE_RUN / 'b8_bf16_full/records.jsonl'
    records = sorted((json.loads(s) for s in path.read_text().splitlines() if s), key=lambda r: r['entry']['observation_id'])
    return [dict(id=r['entry']['observation_id'], prompt=list(r['entry']['prompt_token_ids']), output=list(r['output_ids']),
                 support=r['target_support_file']) for r in records]


def offsets(seqs):
    return np.concatenate([[0], np.cumsum([len(s['output']) for s in seqs])]).astype(np.int64)


def dense_support(path, vocab, device):
    with np.load(path) as a:
        ptr, ids, val = a['indptr'], a['indices'], a['probabilities']
    n = len(ptr) - 1
    out = torch.zeros((n, vocab), dtype=torch.float32, device=device)
    rows = torch.as_tensor(np.repeat(np.arange(n, dtype=np.int64), np.diff(ptr)), device=device)
    out[rows, torch.as_tensor(ids.astype(np.int64), device=device)] = torch.as_tensor(val, device=device)
    return out


def prob_metrics(pa, pr):
    """Original-gate quantities for two post-warp probability matrices (float32, as in the gate)."""
    delta = (pa - pr).abs()
    return dict(tvW=delta.sum(-1) * .5, maxpW=delta.amax(-1), top1_diff=(pa.argmax(-1) != pr.argmax(-1)).double())


def row_metrics(a, r, emitted, chunk=64):
    """Per-row differences between logits a and reference logits r (any float dtypes, same shape)."""
    out = {k: [] for k in METRICS}
    emitted = torch.as_tensor(emitted, dtype=torch.long, device=a.device)
    T = WARP['temperature']
    for s in range(0, a.shape[0], chunk):
        xa, xr = a[s:s + chunk], r[s:s + chunk].to(a.device)
        x, y = xa.to(torch.float64), xr.to(torch.float64)
        d = x - y
        out['max_abs'].append(d.abs().amax(-1))
        out['crms'].append((d - d.mean(-1, keepdim=True)).pow(2).mean(-1).sqrt())
        top = y.topk(20, -1).indices
        dt = d.gather(-1, top)
        out['top20_cmax'].append((dt - dt.mean(-1, keepdim=True)).abs().amax(-1))
        out['tv1'].append((x.softmax(-1) - y.softmax(-1)).abs().sum(-1) * .5)
        la, lr = (x / T).log_softmax(-1), (y / T).log_softmax(-1)
        out['tvT'].append((la.exp() - lr.exp()).abs().sum(-1) * .5)
        e = emitted[s:s + chunk, None]
        out['lpe_a'].append(la.gather(-1, e)[:, 0])
        out['lpe_r'].append(lr.gather(-1, e)[:, 0])
        for k, v in prob_metrics(warp_probs(xa, **WARP), warp_probs(xr, **WARP)).items():
            out[k].append(v.double())
        del x, y, d, la, lr
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


def summarize(m, positions=None):
    """Plain summary of per-row metric arrays; adds position bins when positions are given."""
    fail = (m['tvW'] > GATE['total_variation']) | (m['maxpW'] > GATE['max_probability_error'])
    s = dict(rows=int(len(fail)), gate_fail_rows=int(fail.sum()), gate_fail_fraction=float(fail.mean()),
             top1_diff_rows=int(m['top1_diff'].sum()))
    for k in ('max_abs', 'crms', 'top20_cmax', 'tv1', 'tvT', 'tvW', 'maxpW'):
        if k in m:
            v = m[k]
            s[k] = dict(mean=float(v.mean()), median=float(np.median(v)), p99=float(np.quantile(v, .99)), max=float(v.max()))
    if 'lpe_a' in m:
        d = m['lpe_a'] - m['lpe_r']
        s['emitted_logprob_diff'] = dict(mean=float(d.mean()), sem=float(d.std(ddof=1) / np.sqrt(len(d))), rms=float(np.sqrt((d ** 2).mean())))
    if positions is not None and 'tvT' in m:
        edges = [0, 64, 128, 256, 512, 768, 1025]
        s['by_position'] = [dict(lo=lo, hi=hi, rows=int(sel.sum()), tvT_mean=float(m['tvT'][sel].mean()), tvT_max=float(m['tvT'][sel].max()),
                                 crms_mean=float(m['crms'][sel].mean()), gate_fail_fraction=float(fail[sel].mean()))
                            for lo, hi in zip(edges[:-1], edges[1:]) for sel in [(positions >= lo) & (positions < hi)] if sel.any()]
    return s


class Recorder:
    """Accumulates per-row metrics for (variant, reference) pairs and writes npz + json summaries."""

    def __init__(self, out, seqs_by_set):
        self.out = Path(out); self.out.mkdir(parents=True, exist_ok=True)
        self.sets = seqs_by_set; self.rows = {}; self.summary = {}

    def add(self, set_name, variant, ref_name, seq_index, metrics):
        self.rows.setdefault((set_name, variant, ref_name), {})[seq_index] = metrics

    def finish(self, extra=None):
        for (set_name, variant, ref_name), per_seq in sorted(self.rows.items()):
            seqs = self.sets[set_name]
            if sorted(per_seq) != list(range(len(seqs))):
                raise ValueError(f'Incomplete coverage for {set_name}/{variant}/{ref_name}')
            m = {k: np.concatenate([per_seq[i][k] for i in range(len(seqs))]) for k in per_seq[0]}
            pos = np.concatenate([np.arange(len(s['output'])) for s in seqs])
            seq = np.concatenate([np.full(len(s['output']), i) for i, s in enumerate(seqs)])
            np.savez_compressed(self.out / f'rows_{set_name}_{variant}_vs_{ref_name}.npz', position=pos, sequence=seq, **m)
            self.summary[f'{set_name}/{variant}/vs_{ref_name}'] = summarize(m, pos)
        payload = dict(summary=self.summary, warp=WARP, gate=GATE, **(extra or {}))
        tmp = self.out / 'summary.json.tmp'
        tmp.write_text(json.dumps(payload, indent=1) + '\n'); tmp.replace(self.out / 'summary.json')
        return payload


class RefStore:
    """Reference logits on disk as float32 [total_rows, vocab], sliced per sequence."""

    def __init__(self, path, seqs, vocab, mode='r'):
        self.off = offsets(seqs)
        self.data = np.lib.format.open_memmap(path, mode=mode, dtype=np.float32, shape=(int(self.off[-1]), vocab)) if mode == 'w+' \
            else np.load(path, mmap_mode='r')
        if self.data.shape != (int(self.off[-1]), vocab):
            raise ValueError('Reference store shape differs from the sequence set')

    def put(self, i, logits):
        self.data[self.off[i]:self.off[i + 1]] = logits.detach().to(torch.float32).cpu().numpy()

    def get(self, i, device):
        return torch.as_tensor(np.ascontiguousarray(self.data[self.off[i]:self.off[i + 1]])).to(device)
