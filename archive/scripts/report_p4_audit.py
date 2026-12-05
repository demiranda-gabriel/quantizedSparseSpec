"""Check the sealed held-state samples against saved CSR probabilities and report both arms."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from report_p4 import ROOT, check, read, save, table_row


def supports(path):
    with np.load(path, allow_pickle=False) as a:
        ptr,ids,values=(a[k] for k in ('indptr','indices','probabilities'))
    check(len(ptr)==41 and ptr[0]==0 and ptr[-1]==len(ids)==len(values) and
          np.all(np.diff(ptr)>0) and values.dtype==np.float32,path)
    return [(ids[i:j],values[i:j]) for i,j in zip(ptr[:-1],ptr[1:])]


def summarize(root, arm, cap, budget, source_name):
    plan=read(root/'plan.json')
    result=read(root/'result.json')
    source=plan['native_plan']
    key=plan['fingerprint']
    check(key==hashlib.sha256(json.dumps({k:v for k,v in plan.items() if k!='fingerprint'},sort_keys=True).encode()).hexdigest(),root)
    check((root/'DONE').is_file() and result['complete'] and result['status']=='DIAGNOSTIC_COMPLETE'
          and not result['unsealed_attempts'] and result['fingerprint']==key and plan['arm']==arm and source['config']['budget']==budget
          and Path(plan['source_run']).resolve()==(ROOT.parent/'P4'/source_name).resolve()
          and source['config']['diagnostic_cap']==cap and plan['overhead']==source['overhead']
          and plan['steps']==result['sampled_steps']==32 and result['strata_counts']==[8]*4,root)
    metrics={k:[] for k in ('normal_matched','normal_single')}
    cases=sorted((root/'cases').glob('*/result.json'))
    check(len(cases)==32,root)
    contexts=[];phases=set();identities=set()
    for p in cases:
        case=read(p)
        check(case['fingerprint']==key and all(case[k] for k in ('actual_prefix_and_pages_held',
              'full_KV_before_after_bitwise_equal','pending_snapshot_bitwise_equal','live_roles_phase_probabilities_unchanged')),p)
        seal=read(root/f"attempt{case['attempt']}_target_audit.json")
        check(seal['target_weights_unchanged'] and seal['fingerprint']==key,p)
        phases.add(case['verify_path']['phase'])
        contexts.extend(case['scene']['past'])
        identities.update(case['scene']['ids'])
        for kind in ('verify',*metrics):
            path=p.parent/(kind+'_supports.npz')
            check(hashlib.sha256(path.read_bytes()).hexdigest()==case['artifacts'][path.name],path)
            rows=supports(path)
            if kind=='verify':
                reference=rows
                continue
            stored=[r for r in case['rows'] if r['comparison']==kind]
            check(len(stored)==40,p)
            for i,((ia,va),(ib,vb)) in enumerate(zip(reference,rows)):
                equal=np.array_equal(ia,ib) and np.array_equal(va.view(np.uint32),vb.view(np.uint32))
                union=np.union1d(ia,ib)
                diff=np.zeros(len(union),dtype=np.float64)
                diff[np.searchsorted(union,ia)]+=va
                diff[np.searchsorted(union,ib)]-=vb
                tv=float(np.abs(diff).sum()/2)
                check(stored[i]['row']==i and stored[i]['bitwise_equal']==equal and stored[i]['total_variation']==tv,p)
                metrics[kind].append((equal,tv))
    summary={}
    for kind,values in metrics.items():
        matches=sum(v[0] for v in values)
        tv=[v[1] for v in values]
        entry=dict(rows=len(values),matches=matches,differing=len(values)-matches,
                   differing_fraction=(len(values)-matches)/len(values),tv_mean=float(np.mean(tv)),tv_max=max(tv))
        producer=result['comparisons'][kind]
        check(producer['rows']==entry['rows'] and producer['bitwise_equal_rows']==matches and
              np.isclose(producer['TV']['mean'],entry['tv_mean'],rtol=1e-12,atol=0)
              and producer['TV']['max']==entry['tv_max'],root)
        summary[kind]=entry
    return dict(cap=cap,arm=arm,sparse_budget=budget if arm=='w4_sparse' else None,batch=8,k=4,steps=len(cases),counts_by_stratum=result['strata_counts'],
                observed_prefix_range=[min(contexts),max(contexts)],observations=len(identities),phases=sorted(phases),
                stored_bytes=result['actual_size']['total_file_bytes'],comparisons=summary,
                source=plan['source_run'],source_plan=source['fingerprint'],audit_plan=key)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-five-percent',help='Measured resource reason for omitting the optional 5% sparse comparison')
    args=parser.parse_args()
    rows=[]
    lines=['# Qwen3-8B held-state probability audit','',
           'Batch 8, stride 4, BF16 target and KV, and W4 draft weights. Each sampled VERIFY call supplies 40 probability rows from eight requests and five query positions. Both NORMAL comparisons use the same target weights, token IDs and causal KV pages as that VERIFY call. NORMAL(5) processes the five positions together. NORMAL(1) processes each position individually on the VERIFY-built cache.','',
           '| Cap | Draft | VERIFY steps | Comparison | Rows | Bitwise matches | Differing | Differing fraction | Mean TV | Largest TV |',
           '|---:|---|---:|---|---:|---:|---:|---:|---:|---:|']
    cap=4096
    configurations=[('audit_4096_w4_sparse20','w4_sparse',.20,'instr20_4096_b8_r1','W4 sparse 20%'),
                    ('audit_4096_w4_full','w4_full',.05,'instr_4096_b8_r1','W4 full')]
    if not args.skip_five_percent:
        configurations.append(('audit_4096_w4_sparse','w4_sparse',.05,'instr_4096_b8_r1','W4 sparse 5%'))
    for directory,arm,budget,source_name,label in configurations:
        row=summarize(ROOT/directory,arm,cap,budget,source_name)
        row['label']=label
        rows.append(row)
        for kind,m in row['comparisons'].items():
            lines.append(table_row([cap,label,row['steps'],'NORMAL(5)' if kind=='normal_matched' else 'NORMAL(1)',
                                    m['rows'],m['matches'],m['differing'],f"{m['differing_fraction']:.6f}",
                                    f"{m['tv_mean']:.9f}",f"{m['tv_max']:.9f}"]))
    lines+=['','Matches compare the full warped FP32 sampling distribution bitwise. TV is half the sum of the absolute probability differences over the vocabulary, including rows with zero difference. Counts and TV were recomputed from saved probability supports.','',
            'Each cap and arm sampled the first eight distinct live VERIFY steps in each of four source-derived median-prefix quartiles. The diagnostic used staged rows, the parallel CDF and folded STALL. It captured VERIFY before folded STALL consumed its output and checked the held KV byte-for-byte after restoring the query suffix. The raw logits and probability supports were saved for all 32 steps. The first step also has a reconstructible KV journal. Each cap and arm had a 19 GB limit including scratch.','',
            '| Cap | Draft | Sampled prefix range | Distinct request IDs | KV buffer phases | Stored GB |','|---:|---|---|---:|---|---:|']
    for r in rows:
        lines.append(table_row([r['cap'],r['label'],'–'.join(map(str,r['observed_prefix_range'])),r['observations'],
                                ', '.join(map(str,r['phases'])),r['stored_bytes']/1e9]))
    scope='These comparisons describe target execution on sampled live VERIFY-built states. Rows within a step are correlated. The sample does not certify trajectory replay, a rebuilt NORMAL-only cache, Hugging Face equivalence or end-to-end generation exactness.'
    lines+=['',scope]
    if args.skip_five_percent:lines+=['',args.skip_five_percent]
    save('audit_report',dict(rows=rows,scope=scope,optional_5pct_omission=args.skip_five_percent),lines)


if __name__=='__main__':main()
