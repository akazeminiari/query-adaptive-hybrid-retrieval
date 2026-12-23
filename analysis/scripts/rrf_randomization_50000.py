#!/usr/bin/env python3
"""Six exploratory fixed-K random-allocation tests for RRF tie policies.

Consumes rrf_tie_results/per_query.csv from rrf_tie_audit_fixed.py.
No qrels or retriever rerun needed once that audit completed successfully.

For each of SCIDOCS and Android, and each deterministic tie policy
(docid, bm25, dense), perform 50,000 Monte Carlo allocations without
replacement with exactly K dense calls. Test statistic = observed routed
mean nDCG@5, with the original router decisions held fixed. The one-sided
p-value is (1 + #random scores >= observed - 1e-14)/(draws + 1).

Reports raw p, Holm across all six exploratory tests, and Holm within
three policies per dataset. These post hoc results DO NOT replace the
original two-dataset confirmatory test family.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

RULES = ('docid','bm25','dense')
EXPECTED = {
    'SCIDOCS': {'n':1000,'k':654,'bm25':0.125249,'hybrid':0.165636,'router':0.152971},
    'Android': {'n':699,'k':227,'bm25':0.364693,'hybrid':0.477525,'router':0.415085},
}

def holm(p_values):
    values=np.asarray(p_values,float)
    order=np.argsort(values,kind='stable')
    out=np.empty(len(values),float)
    carry=0.
    for rank,idx in enumerate(order):
        carry=max(carry,min(1.,(len(values)-rank)*values[idx]))
        out[idx]=carry
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,default=Path('rrf_tie_results/per_query.csv'))
    ap.add_argument('--outdir',type=Path,default=Path('rrf_tie_results/randomization_50000'))
    ap.add_argument('--draws',type=int,default=50000)
    ap.add_argument('--seed',type=int,default=20261109)
    ap.add_argument('--save-draws',action='store_true',help='Save each Monte Carlo draw to CSV')
    args=ap.parse_args()
    if args.draws<1000:raise ValueError('Use >= 1000 draws; 50000 for the reported analysis.')
    if not args.input.is_file():raise FileNotFoundError(f'Cannot find {args.input}. First run rrf_tie_audit_fixed.py to produce per_query.csv.')
    data=pd.read_csv(args.input,dtype={'query_id':str},encoding='utf-8-sig')
    required=['dataset','query_id','router11_dense','bm25_ndcg5']+[f'hybrid_{r}_ndcg5' for r in RULES]
    absent=[name for name in required if name not in data.columns]
    if absent:raise ValueError(f'Missing columns: {absent}')
    if set(data['dataset'])!=set(EXPECTED):raise ValueError(f'Unexpected dataset names: {sorted(set(data.dataset))}; expected SCIDOCS, Android')
    rows=[]; draw_rows=[]
    for name,expected in EXPECTED.items():
        d=data.loc[data.dataset.eq(name)].copy()
        n=len(d)
        if d.query_id.isna().any() or d.query_id.duplicated().any():raise ValueError(f'{name}: query IDs missing or duplicated')
        if d[required[2:]].isna().any().any():raise ValueError(f'{name}: missing numeric values')
        calls=d.router11_dense.to_numpy(dtype=int)
        if not np.all((calls==0)|(calls==1)):raise ValueError(f'{name}: invalid binary router decisions')
        k=int(calls.sum())
        if (n,k)!=(expected['n'],expected['k']):raise ValueError(f'{name}: N={n} K={k}; expected {expected["n"]}/{expected["k"]}')
        bm=d.bm25_ndcg5.to_numpy(float)
        hybrid=np.column_stack([d[f'hybrid_{r}_ndcg5'].to_numpy(float) for r in RULES]);gain=hybrid-bm[:,None]
        if not (np.isfinite(gain).all() and (bm>=0).all() and (bm<=1).all() and (hybrid>=0).all() and (hybrid<=1).all()):
            raise ValueError(f'{name}: non-finite or out-of-range effectiveness')
        observed=bm.mean()+np.sum(gain[calls==1],axis=0)/n
        exact_random=bm.mean()+(k/n)*gain.mean(axis=0)
        if max(abs(bm.mean()-expected['bm25']),abs(hybrid[:,0].mean()-expected['hybrid']),abs(observed[0]-expected['router']))>1e-5:
            raise ValueError(f'{name}: original results do not match archive: BM25={bm.mean()}, Hybrid={hybrid[:,0].mean()}, Router={observed[0]}')
        rng=np.random.default_rng(args.seed) # each dataset starts from original seed
        simulated=np.empty((args.draws,len(RULES)),dtype=float)
        for i in range(args.draws):
            ix=rng.choice(n,size=k,replace=False)
            simulated[i]=bm.mean()+gain[ix].sum(axis=0)/n
            if args.save_draws:
                draw_rows.append({'dataset':name,'draw':i+1,**{r:simulated[i,j] for j,r in enumerate(RULES)}})
        for j,rule in enumerate(RULES):
            exceed=int(np.count_nonzero(simulated[:,j]>=observed[j]-1e-14))
            raw=(1+exceed)/(args.draws+1)
            row={'dataset':name,'rule':rule,'n':n,'dense_calls':k,'bm25_ndcg5':bm.mean(),
                 'hybrid_ndcg5':hybrid[:,j].mean(),'router_ndcg5':observed[j],
                 'random_exact_expected_ndcg5':exact_random[j],
                 'router_minus_random_exact':observed[j]-exact_random[j],
                 'random_monte_carlo_mean':simulated[:,j].mean(),
                 'random_null_p025':np.quantile(simulated[:,j],.025),
                 'random_null_p975':np.quantile(simulated[:,j],.975),
                 'exceed_draws':exceed,'raw_one_sided_p':raw,
                 'seed':args.seed,'draws':args.draws,
                 'inference_status':'post hoc exploratory; frozen original router decisions'}
            rows.append(row)
            print(f'{name:8s} {rule:5s} Router={observed[j]:.6f} RandomE={exact_random[j]:.6f} '
                  f'Delta={observed[j]-exact_random[j]:+.6f} exceed={exceed}/{args.draws} p={raw:.6f}')
    frame=pd.DataFrame(rows)
    frame['holm_p_across_six']=holm(frame.raw_one_sided_p.to_numpy())
    frame['holm_p_within_dataset_three']=np.nan
    for name in EXPECTED:
        mask=frame.dataset.eq(name)
        frame.loc[mask,'holm_p_within_dataset_three']=holm(frame.loc[mask,'raw_one_sided_p'].to_numpy())
    args.outdir.mkdir(parents=True,exist_ok=True)
    frame.to_csv(args.outdir/'randomization_summary.csv',index=False,float_format='%.12g')
    if args.save_draws:pd.DataFrame(draw_rows).to_csv(args.outdir/'randomization_draws.csv',index=False)
    print('\nHolm-adjusted (all 6 exploratory tests):')
    print(frame[['dataset','rule','raw_one_sided_p','holm_p_across_six','holm_p_within_dataset_three']].to_string(index=False))
    print('\nSaved to:',args.outdir/'randomization_summary.csv')

if __name__=='__main__':main()
