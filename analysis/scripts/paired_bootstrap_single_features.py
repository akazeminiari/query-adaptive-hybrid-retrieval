#!/usr/bin/env python3
"""Paired query bootstrap for frozen single-feature policies and retrospective target-matched-K.
Inputs are local archival CSVs. Does not retune frozen source-only models.
All differences are Router-11 MINUS baseline. Percentile CIs are exploratory.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

BASE = {'SCIDOCS':'scidocs_gbdt_per_query.csv', 'Android':'android_gbdt_per_query.csv'}
EXPECTED = {'SCIDOCS': (1000,654,.152971), 'Android': (699,227,.415085)}

def run(args):
 root=Path(args.root).resolve(); out=root/args.out;out.mkdir(parents=True,exist_ok=True)
 feats=pd.read_csv(root/'single_feature_per_query.csv', dtype={'query_id':str})
 recorded=pd.read_csv(root/'single_feature_transfer.csv')
 rows=[];checks=[]
 for ds,fn in BASE.items():
  base=pd.read_csv(root/fn,dtype={'query_id':str}); n,k,router_expected=EXPECTED[ds]
  assert base.query_id.is_unique and len(base)==n,(ds,'invalid base IDs')
  base=base.sort_values('query_id').reset_index(drop=True)
  b=base.bm25_ndcg5.to_numpy(float); h=base.hybrid_ndcg5.to_numpy(float); gain=h-b
  orig=base.router11_dense.to_numpy(int)
  router=b+orig*gain
  assert int(orig.sum())==k and abs(router.mean()-router_expected)<5e-6, 'Router reproduction mismatch'
  ds_feat=feats.loc[feats.dataset==ds].copy()
  records=recorded.loc[(recorded.dataset==ds)&(recorded.method!='Router-11')].copy()
  assert len(records)==11
  diffs=[];metadata=[]
  for rec in records.itertuples(index=False):
   sf=ds_feat.loc[ds_feat.method==rec.method].copy()
   assert len(sf)==n and sf.query_id.is_unique,(ds,rec.method,'duplicate/missing')
   sf=sf.set_index('query_id').reindex(base.query_id)
   assert not sf.probability.isna().any(),(ds,rec.method,'missing rows')
   fixed=sf.frozen_dense.to_numpy(int)
   assert int(fixed.sum())==int(rec.dense_calls)
   prob=sf.probability.to_numpy(float)
   matched_idx=np.lexsort((base.query_id.to_numpy(), -prob))[:k]
   matched=np.zeros(n,dtype=int);matched[matched_idx]=1
   for policy,route in [('source_frozen',fixed),('target_matched_K_retrospective',matched)]:
    values=b+route*gain
    ref_mean=float(rec.router_ndcg5 if policy=='source_frozen' else rec.retrospective_matchedK_ndcg5)
    assert abs(values.mean()-ref_mean)<5e-6, (ds,rec.method,policy,values.mean(),ref_mean)
    diffs.append(router-values)
    metadata.append(dict(dataset=ds,baseline=rec.method,policy=policy,n=n,
       router_K=k,baseline_K=int(route.sum()),router_ndcg5=float(router.mean()),
       baseline_ndcg5=float(values.mean()),diff_router_minus_baseline=float((router-values).mean()),
       changed_decisions=int(np.count_nonzero(orig!=route))))
  D=np.column_stack(diffs)
  rng=np.random.default_rng(args.seed+(0 if ds=='SCIDOCS' else 1))
  boot=np.empty((args.repeats,D.shape[1]),dtype=np.float64)
  for lo in range(0,args.repeats,args.batch):
   hi=min(args.repeats,lo+args.batch)
   ids=rng.integers(0,n,size=(hi-lo,n))
   boot[lo:hi]=D[ids].mean(axis=1)
  # Pointwise percentile and conservative Bonferroni simultaneous CIs
  for col,row in enumerate(metadata):
   bc=boot[:,col]
   lo,hi=np.quantile(bc,[.025,.975]);row.update(ci95_low=float(lo),ci95_high=float(hi),bootstrap_draws=args.repeats)
   # 11 feature comparisons within each dataset/policy; conservative familywise 95% coverage
   alpha=.05/11
   blo,bhi=np.quantile(bc,[alpha/2,1-alpha/2])
   row.update(ci95_bonferroni_11_low=float(blo),ci95_bonferroni_11_high=float(bhi),
              ci95_excludes_zero=bool(lo>0 or hi<0),ci95_bonferroni_excludes_zero=bool(blo>0 or bhi<0))
   rows.append(row)
  checks.append(dict(dataset=ds,query_count=n,router_K=k,router_ndcg5=float(router.mean()),
                     features=len(records),bootstrap_repeats=args.repeats))
 result=pd.DataFrame(rows)
 result.to_csv(out/'paired_bootstrap_all_44.csv',index=False,float_format='%.9f')
 pd.DataFrame(checks).to_csv(out/'validation.csv',index=False)
 shortlisted=['bm25_margin','bm25_score_drop','top5_document_diversity','bm25_top1','top1_query_coverage']
 result[result.baseline.isin(shortlisted)].to_csv(out/'paired_bootstrap_shortlist.csv',index=False,float_format='%.9f')
 for ds in BASE:
  print('\n',ds)
  for policy in ['source_frozen','target_matched_K_retrospective']:
   v=result[(result.dataset==ds)&(result.policy==policy)&result.baseline.isin(shortlisted)]
   print('\n',policy,'(difference = Router-11 minus baseline)')
   print(v[['baseline','router_K','baseline_K','diff_router_minus_baseline','ci95_low','ci95_high','ci95_bonferroni_11_low','ci95_bonferroni_11_high']].to_string(index=False,float_format=lambda x:f'{x:+.6f}'))
 print('\nOutput directory:',out)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--root',default='.');parser.add_argument('--out',default='paired_bootstrap_results');parser.add_argument('--repeats',type=int,default=20000);parser.add_argument('--batch',type=int,default=250);parser.add_argument('--seed',type=int,default=20261109)
 run(parser.parse_args())
