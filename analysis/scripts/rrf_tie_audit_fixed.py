#!/usr/bin/env python3
"""Audit RRF top-5 tie sensitivity from archived per-query CSVs and BEIR qrels.

Run from repository root, with downloaded BEIR datasets in datasets/:
 python rrf_tie_audit.py --root . --datasets-dir datasets --repeats 200

Outputs summary.csv, per_query.csv, random_repeats.csv under --outdir.
No retriever is rerun; training labels and frozen router decisions are unchanged.
"""
import argparse
import ast
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

K_RRF = 10
REQUIRED = ('query_id','bm25_ndcg5','hybrid_ndcg5','router11_dense',
            'bm25_top5','dense_top5','hybrid_top5')


def parse_ranked(s):
    r = ast.literal_eval(s)
    assert isinstance(r, list) and len(r) == 5, f'Unexpected rank list: {str(s)[:80]}'
    return list(map(str, r))


def load_qrels(root, dataset):
    # Standard BEIR directory structures.
    if dataset == 'SCIDOCS':
        options = [root/'scidocs/qrels/test.tsv',root/'scidocs/qrels/test.csv']
    else:
        options = [root/'cqadupstack/android/qrels/test.tsv',
                   root/'cqadupstack/android/qrels/test.csv',
                   root/'android/qrels/test.tsv',
                   root/'cqadupstack/qrels/android/test.tsv',
                   root/'cqadupstack/qrels/android.tsv']
    path = next((p for p in options if p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            f'{dataset}: BEIR qrels missing. Expected one of:\n' +
            '\n'.join(str(p) for p in options) +
            '\nDownload the official BEIR scidocs.zip and cqadupstack.zip into --datasets-dir.')
    df = pd.read_csv(path,sep='\t' if path.suffix=='.tsv' else ',',dtype=str)
    # Public BEIR qrels use query-id, corpus-id, score.
    df.columns = [s.lstrip('\ufeff').strip() for s in df.columns]
    if not {'query-id','corpus-id','score'}.issubset(df.columns):
        raise ValueError(f'Unexpected BEIR qrels headers: {df.columns.tolist()}')
    qrels=defaultdict(dict)
    for q,d,rel in zip(df['query-id'],df['corpus-id'],df['score']):
        qrels[str(q)][str(d)] = int(float(rel))
    return qrels, path


def ndcg_at_5(rank, rel):
    ideal=sorted(rel.values(),reverse=True)[:5]
    denom=sum((2**x-1)/np.log2(i+2) for i,x in enumerate(ideal))
    if not denom:return 0.0
    return float(sum((2**rel.get(d,0)-1)/np.log2(i+2) for i,d in enumerate(rank[:5]))/denom)


def rrf_candidates(b,d):
    scores=defaultdict(float)
    for docs in (b,d):
        for pos,doc in enumerate(docs,1):
            scores[doc]+=1/(K_RRF+pos)
    return scores


def sorted_rrf(scores,b,d,policy,rng=None):
    # predefine category tie priority, not relevance-dependent.
    bm={doc:i for i,doc in enumerate(b)}
    de={doc:i for i,doc in enumerate(d)}
    docs=list(scores)
    if policy=='docid':
        return sorted(docs,key=lambda x:(-scores[x],x))[:5]
    if policy=='bm25':
        return sorted(docs,key=lambda x:(-scores[x],bm.get(x,99),x))[:5]
    if policy=='dense':
        return sorted(docs,key=lambda x:(-scores[x],de.get(x,99),x))[:5]
    if policy=='random':
        # independent seeded random secondary keys; stable within a draw.
        tiekeys={doc:float(rng.random()) for doc in docs}
        return sorted(docs,key=lambda x:(-scores[x],tiekeys[x],x))[:5]
    raise ValueError(policy)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('.'))
    ap.add_argument('--datasets-dir',type=Path,default=Path('datasets'))
    ap.add_argument('--outdir',type=Path,default=Path('rrf_tie_results'))
    ap.add_argument('--repeats',type=int,default=200)
    ap.add_argument('--seed',type=int,default=20261222)
    a=ap.parse_args()
    if a.repeats<10:raise ValueError('Use at least 10 random tie-breaking repetitions')
    root=a.root.resolve()
    datasets=(a.datasets_dir if a.datasets_dir.is_absolute() else root/a.datasets_dir).resolve()
    dest=(a.outdir if a.outdir.is_absolute() else root/a.outdir).resolve()
    dest.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(a.seed)
    # Important: 'router_call' is distinct from variant 'dense' (Dense-priority nDCG).
    summaries=[];perq=[];rep_rows=[]
    for dataset,filename in [('SCIDOCS','scidocs_per_query.csv'),
                             ('Android','cqadupstack_android_per_query.csv')]:
        qrels,qrelspath=load_qrels(datasets,dataset)
        df=pd.read_csv(root/'results'/filename,dtype={'query_id':str},encoding='utf-8-sig')
        for c in REQUIRED:
            if c not in df:raise ValueError(f'{filename}: missing {c}')
        if df.query_id.duplicated().any():raise ValueError('Duplicate query IDs')
        records=[]
        errors=0
        for _,rec in df.iterrows():
            qid=str(rec['query_id'])
            if qid not in qrels:raise ValueError(f'No qrels for query {qid}')
            b,d,h=(parse_ranked(rec[x]) for x in ('bm25_top5','dense_top5','hybrid_top5'))
            scores=rrf_candidates(b,d)
            baseline=sorted_rrf(scores,b,d,'docid')
            if h!=baseline:raise ValueError(f'Archived RRF rank mismatch at {qid}')
            orig=ndcg_at_5(baseline,qrels[qid]); bm=ndcg_at_5(b,qrels[qid]);
            if max(abs(orig-float(rec['hybrid_ndcg5'])),abs(bm-float(rec['bm25_ndcg5'])))>1e-6:
                errors+=1
            vals=sorted(scores.values(),reverse=True)
            internal=any(abs(vals[j]-vals[j+1])<1e-13 for j in range(4))
            border=len(vals)>5 and abs(vals[4]-vals[5])<1e-13
            variants={p:ndcg_at_5(sorted_rrf(scores,b,d,p),qrels[qid])
                      for p in ('docid','bm25','dense')}
            records.append({'qid':qid,'b':b,'d':d,'scores':scores,'bm':bm,
                            'router_call':int(rec['router11_dense']),
                            'internal_tie':internal,'boundary_tie':border,**variants})
            perq.append({'dataset':dataset,'query_id':qid,
                         'internal_tie':int(internal),'boundary_tie':int(border),
                         'router11_dense':int(rec['router11_dense']),
                         'bm25_ndcg5':bm,
                         **{f'hybrid_{k}_ndcg5':v for k,v in variants.items()}})
        if errors:
            raise ValueError(f'{dataset}: {errors} archived nDCG mismatches. '
                             'Check qrels, metric, or rank list before interpreting sensitivity.')
        n=len(records);K=sum(r['router_call'] for r in records)
        expected_n, expected_k = ((1000,654) if dataset == 'SCIDOCS' else (699,227))
        if (n,K) != (expected_n,expected_k):
            raise ValueError(f'{dataset}: unexpected query count/Dense budget: N={n}, K={K}, expected N={expected_n}, K={expected_k}')
        summary={'dataset':dataset,'queries':n,'router_dense_calls':K,'qrels_file':str(qrelspath),
                 'tied_top5_queries':sum(r['internal_tie'] or r['boundary_tie'] for r in records),
                 'tied_boundary_queries':sum(r['boundary_tie'] for r in records)}
        for p in ('docid','bm25','dense'):
            hv=np.array([r[p] for r in records]);bm=np.array([r['bm'] for r in records]);d=np.array([r['router_call'] for r in records]);
            summary[f'{p}_hybrid_ndcg5']=float(hv.mean())
            summary[f'{p}_router11_ndcg5']=float(np.where(d,hv,bm).mean())
            summary[f'{p}_random_expected_ndcg5']=float(bm.mean()+(K/n)*(hv-bm).mean())
            summary[f'{p}_router11_minus_random']=summary[f'{p}_router11_ndcg5']-summary[f'{p}_random_expected_ndcg5']
            summary[f'{p}_positive_gain_queries']=int((hv>bm+1e-12).sum())
            summary[f'{p}_negative_gain_queries']=int((hv<bm-1e-12).sum())
        if abs(summary['docid_router11_ndcg5'] - (0.152971 if dataset == 'SCIDOCS' else 0.415085)) > 1e-5:
            raise ValueError(f'{dataset}: archived router baseline mismatch: {summary["docid_router11_ndcg5"]:.6f}')
        draws=np.empty((a.repeats,3))
        for it in range(a.repeats):
            hv=np.array([ndcg_at_5(sorted_rrf(r['scores'],r['b'],r['d'],'random',rng),qrels[r['qid']]) for r in records])
            bm=np.array([r['bm'] for r in records]);dc=np.array([r['router_call'] for r in records]);
            random_expectation=float(bm.mean()+(K/n)*(hv-bm).mean())
            router=float(np.where(dc,hv,bm).mean())
            draws[it]=[float(hv.mean()),router,router-random_expectation]
            rep_rows.append({'dataset':dataset,'repeat':it+1,'hybrid_ndcg5':draws[it,0],
                             'router11_ndcg5':draws[it,1],
                             'router_minus_random_expected':draws[it,2]})
        for j,label in enumerate(['hybrid_ndcg5','router11_ndcg5','router_minus_random_expected']):
            summary['random_tie_'+label+'_mean']=float(draws[:,j].mean())
            summary['random_tie_'+label+'_p025']=float(np.quantile(draws[:,j],0.025))
            summary['random_tie_'+label+'_p975']=float(np.quantile(draws[:,j],0.975))
        summaries.append(summary)
        print(dataset, 'n',n,'K',K,'internal or boundary',summary['tied_top5_queries'],
              'boundary',summary['tied_boundary_queries'])
        for p in ('docid','bm25','dense'):
            print(f'  {p}: hybrid={summary[p+"_hybrid_ndcg5"]:.6f}, '
                  f'router={summary[p+"_router11_ndcg5"]:.6f}, '
                  f'router-randomE={summary[p+"_router11_minus_random"]:.6f}')
        print('  random tie: router mean',round(summary['random_tie_router11_ndcg5_mean'],6),
              '2.5%-97.5%',(round(summary['random_tie_router11_ndcg5_p025'],6),
                           round(summary['random_tie_router11_ndcg5_p975'],6)))
    pd.DataFrame(summaries).to_csv(dest/'summary.csv',index=False)
    pd.DataFrame(perq).to_csv(dest/'per_query.csv',index=False)
    pd.DataFrame(rep_rows).to_csv(dest/'random_repeats.csv',index=False)
    print('Written:',dest)

if __name__=='__main__':main()
