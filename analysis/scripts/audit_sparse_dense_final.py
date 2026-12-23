#!/usr/bin/env python3
"""Independent post-hoc audit of BM25S-native BM25/Dense experiment.
Run in the generated bm25s_native_sparse_dense_results directory:
 python audit_sparse_dense_final.py --results bm25s_native_sparse_dense_results
This script does NOT train models or rerun retrieval.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

def paired_ci(x, seed, draws=20000):
    x=np.asarray(x,float)
    rng=np.random.default_rng(seed)
    # Chunk to limit memory
    out=[]
    for n in range(0,draws,500):
        take=min(500,draws-n)
        ix=rng.integers(0,len(x),size=(take,len(x)))
        out.extend(x[ix].mean(axis=1))
    a=np.array(out)
    return float(np.quantile(a,.025)),float(np.quantile(a,.975)),float(np.quantile(a,.0125)),float(np.quantile(a,.9875))

def audit_quality(df, dataset, draws, seed):
    required=['bm25_ndcg5','dense_ndcg5','router_ndcg5','router_dense','margin_probability','margin_dense','margin_ndcg5']
    missing=[x for x in required if x not in df]
    if missing:raise ValueError(f'{dataset} missing: {missing}')
    n=len(df); k=int(df.router_dense.sum())
    if len(set(df.query_id.astype(str)))!=n: raise ValueError('Duplicate query ids')
    bm=df.bm25_ndcg5.to_numpy(float); dense=df.dense_ndcg5.to_numpy(float)
    router=df.router_ndcg5.to_numpy(float); gain=dense-bm
    expected=float(bm.mean()+k/n*gain.mean())
    rng=np.random.default_rng(seed)
    ge=0
    for j in range(draws):
        ix=rng.choice(n,k,replace=False)
        ge+=int(bm.mean()+gain[ix].sum()/n >= router.mean()-1e-14)
    probs=df.margin_probability.to_numpy(float)
    # exact K chosen by source-trained margin probabilities; threshold is post-hoc target-budget choice
    idx=np.argsort(-probs,kind='stable')[:k]
    selected=np.zeros(n,bool);selected[idx]=True
    mk=np.where(selected,dense,bm)
    src=df.margin_ndcg5.to_numpy(float)
    results=[]
    for label,v,notes in [('margin_source_frozen',src,'different K; not equal-cost comparison'),('margin_matched_K_retrospective',mk,'same K; target-retrospective selection; NOT deployable')]:
        dif=router-v
        lo,hi,blo,bhi=paired_ci(dif,seed+len(label),draws=min(draws,20000))
        results.append(dict(dataset=dataset,comparison=f'Router minus {label}',N=n,router_K=k,baseline_K=int(df.margin_dense.sum()) if label=='margin_source_frozen' else k,
          router_ndcg5=router.mean(),baseline_ndcg5=v.mean(),delta_ndcg5=dif.mean(),CI95_low=lo,CI95_high=hi,CI97_5_low=blo,CI97_5_high=bhi,notes=notes))
    return results,dict(dataset=dataset,N=n,K=k,bm25_mean=bm.mean(),dense_mean=dense.mean(),router_mean=router.mean(),random_mean=expected,random_p_one_sided=(ge+1)/(draws+1),margin_K=int(df.margin_dense.sum()))

def audit_latency(df,dataset):
    required=['run','system','mean_ms','p50_ms','p95_ms','p99_ms','K']
    if any(c not in df for c in required):raise ValueError(f'{dataset}: latency per-run columns missing')
    expected={'BM25S_only','Dense_only','Hybrid_always','Router_BM25_Dense','Margin_BM25_Dense'}
    if set(df.system)!=expected:raise ValueError(f'{dataset}: unexpected systems {set(df.system)}')
    pv=df.pivot(index='run',columns='system',values='mean_ms')
    if pv.isna().any().any():raise ValueError('Missing run/system')
    d=[]
    for r in sorted(pv.index):
        dense=float(pv.loc[r,'Dense_only']); router=float(pv.loc[r,'Router_BM25_Dense']);hybrid=float(pv.loc[r,'Hybrid_always'])
        d.append(dict(dataset=dataset,run=r,dense_ms=dense,router_ms=router,hybrid_ms=hybrid,router_saving_vs_dense_pct=100*(dense-router)/dense,router_saving_vs_hybrid_pct=100*(hybrid-router)/hybrid))
    summary=[]
    for sys,part in df.groupby('system'):
        summary.append(dict(dataset=dataset,system=sys,runs=len(part),mean_ms=part.mean_ms.mean(),sd_mean_ms=part.mean_ms.std(ddof=1),p50_ms=part.p50_ms.mean(),p95_ms=part.p95_ms.mean(),p99_ms=part.p99_ms.mean(),dense_K=part.K.mean()))
    return d,summary

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--results',type=Path,default=Path('bm25s_native_sparse_dense_results'))
    ap.add_argument('--draws',type=int,default=20000);ap.add_argument('--seed',type=int,default=20261223)
    args=ap.parse_args();root=args.results
    rows=[];check=[];runs=[];lat=[]
    for i,name in enumerate(('SCIDOCS','Android')):
        pq=root/f'{name}_native_per_query.csv'
        lr=root/f'{name}_direct_latency_per_run.csv'
        if not pq.exists():print(f'MISSING: {pq}; cannot perform matched-K bootstrap')
        else:
            r,s=audit_quality(pd.read_csv(pq),name,args.draws,args.seed+i*17);rows+=r;check.append(s)
        if not lr.exists():print(f'MISSING: {lr}; cannot audit five runs')
        else:
            a,b=audit_latency(pd.read_csv(lr),name);runs+=a;lat+=b
    out=root/'independent_audit';out.mkdir(parents=True,exist_ok=True)
    for fname,data in [('paired_bootstrap_margin.csv',rows),('effectiveness_check.csv',check),('latency_savings_per_run.csv',runs),('latency_run_summary.csv',lat)]:
        if data:pd.DataFrame(data).to_csv(out/fname,index=False);print('CREATED:',out/fname)
    proto=root/'protocol.json'
    if proto.exists():
        d=json.loads(proto.read_text(encoding='utf-8'))
        print('Embedding preparation time is cache-load time when existing fingerprinted NPY cache was used; not necessarily full encoding time.')
        for name in ['scifact_source','SCIDOCS','Android']:
            print(name,'embedding_prepare_s',d.get(name,{}).get('embedding_prepare_s'))
    print('Done. 95% percentile bootstrap CI; 97.5% CI for familywise 2-dataset Bonferroni exploratory comparison.')
if __name__=='__main__':main()
