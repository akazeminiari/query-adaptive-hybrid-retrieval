#!/usr/bin/env python3
"""Source-only one-feature baselines, transfer ROC-AUC and dense-only retrieval.
Run from the project directory containing data/scifact/, results/ and datasets/.
Exploratory sensitivity study. Does not retune feature directions or thresholds on targets.
"""
import argparse
import ast
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

FEATURES=['query_length','unique_terms','bm25_top1','bm25_top2','bm25_margin','bm25_top5_mean',
 'top1_query_coverage','top5_query_coverage','top1_title_coverage','bm25_score_drop','top5_document_diversity']
DATASETS={'SCIDOCS':'results/scidocs_per_query.csv',
          'Android':'results/cqadupstack_android_per_query.csv'}
EXPECTED={'SCIDOCS':(1000,654,.165636,.152971),'Android':(699,227,.477525,.415085)}


def model():
 return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight='balanced',random_state=42))

def fit_source(X,y):
 skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
 oof=np.zeros(len(y),dtype=float)
 for tr,te in skf.split(X,y):
  m=model();m.fit(X[tr],y[tr]);oof[te]=m.predict_proba(X[te])[:,1]
 threshold=float(np.quantile(oof,.5))
 m=model();m.fit(X,y)
 return m,threshold,float(roc_auc_score(y,oof)),float(m[-1].coef_[0][0]) if X.shape[1]==1 else None

def load_qrels(root,name):
 paths=([root/'datasets/scidocs/qrels/test.tsv',root/'datasets/scidocs/qrels/test.csv'] if name=='SCIDOCS' else [
  root/'datasets/cqadupstack/android/qrels/test.tsv',root/'datasets/cqadupstack/android/qrels/test.csv',
  root/'datasets/android/qrels/test.tsv'])
 path=next((p for p in paths if p.exists()),None)
 if path is None: raise FileNotFoundError(f'{name}: qrels not found; checked: {paths}')
 with path.open(encoding='utf-8-sig',newline='') as f:
  reader=csv.reader(f,delimiter='\t' if path.suffix=='.tsv' else ',')
  rows=list(reader)
 head=[x.strip().lower().replace('_','-') for x in rows[0]]
 if 'query-id' in head and 'corpus-id' in head:
  qi=head.index('query-id');di=head.index('corpus-id');ri=next((head.index(k) for k in ('score','relevance') if k in head),2);body=rows[1:]
 else:
  qi,di,ri=0,1,2;body=rows
 result={}
 for a in body:
  if len(a)<=max(qi,di,ri):continue
  try:v=float(a[ri])
  except ValueError:continue
  result.setdefault(str(a[qi]),{})[str(a[di])]=v
 return result,str(path)

def calc_ndcg(ids,rel):
 ideal=sorted(rel.values(),reverse=True)[:5]
 def dcg(vals):return sum((2.**float(v)-1.)/np.log2(i+2) for i,v in enumerate(vals))
 denom=dcg(ideal)
 return dcg([rel.get(str(x),0.) for x in ids[:5]])/denom if denom>0 else 0.

def read_target(path):
 df=pd.read_csv(path,dtype={'query_id':str})
 for col in ('features','bm25_top5','dense_top5','hybrid_top5'):
  if col not in df:raise ValueError(f'Missing {col} in {path}')
 parsed=df.features.map(lambda s: json.loads(s) if isinstance(s,str) else s)
 if (parsed.map(len)!=11).any():raise ValueError(f'Expected 11 features in {path}')
 X=np.asarray(parsed.tolist(),dtype=float)
 if not np.isfinite(X).all():raise ValueError('Feature matrix contains NaN/inf')
 return df,X

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--root',type=Path,default=Path('.'))
 ap.add_argument('--out',type=Path,default=Path('baseline_auc_results'))
 ap.add_argument('--skip-dense',action='store_true',help='Skip qrels and dense-only evaluation')
 args=ap.parse_args();root=args.root.resolve();out=(root/args.out);out.mkdir(parents=True,exist_ok=True)
 trainpath=root/'data/scifact/router_train_enriched.csv'
 train=pd.read_csv(trainpath,dtype={'query_id':str});train=train.loc[train['split']=='train'].copy().reset_index(drop=True)
 if len(train)!=647:raise ValueError(f'Expected 647 source train examples; got {len(train)}')
 for name in FEATURES:
  if name not in train:raise ValueError(f'Missing SciFact feature {name}')
 X=train[FEATURES].to_numpy(float);y=train.hybrid_helpful.to_numpy(int)
 if (not np.isfinite(X).all()) or y.sum()!=134:raise ValueError('Source features/labels inconsistent with archived SciFact')
 rows=[];models={};audit=[]
 full,t_full,auc_full,_=fit_source(X,y);models['Router-11']=(full,t_full)
 audit.append(dict(method='Router-11',source_positives=int(y.sum()),source_oof_auc=auc_full,source_oof_threshold=t_full,direction='learned multivariate'))
 if abs(t_full-.4994615425)>1e-5:raise ValueError(f'Frozen Router threshold unexpected: {t_full}')
 for j,f in enumerate(FEATURES):
  m,t,auc,coef=fit_source(X[:,j:j+1],y)
  models[f]=(m,t)
  audit.append(dict(method=f,source_positives=int(y.sum()),source_oof_auc=auc,source_oof_threshold=t,direction='high' if coef>0 else 'low'))
 pd.DataFrame(audit).to_csv(out/'source_models.csv',index=False)
 auc_rows=[];dense_rows=[];baseline_rows=[];query_rows=[]
 for dataset,relative in DATASETS.items():
  df,Z=read_target(root/relative)
  n,K,hybrid_expected,router_expected=EXPECTED[dataset]
  if len(df)!=n:raise ValueError(f'{dataset}: expected {n} rows, got {len(df)}')
  bm=df.bm25_ndcg5.to_numpy(float);hy=df.hybrid_ndcg5.to_numpy(float);gain=hy-bm
  original_route=df.router11_dense.to_numpy(int)
  assert int(original_route.sum())==K
  obs_router=np.where(original_route,hy,bm).mean()
  if abs(np.mean(hy)-hybrid_expected)>5e-6 or abs(obs_router-router_expected)>5e-6:raise ValueError(f'{dataset}: original reference differs')
  probs={};routes={}
  for name,(m,t) in models.items():
   x=Z if name=='Router-11' else Z[:,FEATURES.index(name):FEATURES.index(name)+1]
   p=m.predict_proba(x)[:,1];decision=(p>=t).astype(int)
   probs[name]=p;routes[name]=decision
   if name=='Router-11':
    mismatches=int((decision!=original_route).sum())
    max_diff=np.max(abs(p-df.router11_probability.to_numpy(float)))
    if mismatches or max_diff>1e-5:raise ValueError(f'{dataset}: original Router NOT reproduced; decisions={mismatches}, max_prob_error={max_diff}')
   k=int(decision.sum());score=float((bm+decision*gain).mean());randomE=float(bm.mean()+(k/n)*gain.mean())
   # Matched-K uses target-domain ranks, hence purely retrospective.
   indices=np.lexsort((df.query_id.astype(str).to_numpy(),-p))[:K]
   chosen=np.zeros(n,dtype=int);chosen[indices]=1
   matched=float((bm+chosen*gain).mean())
   baseline_rows.append(dict(dataset=dataset,method=name,direction=next((a['direction'] for a in audit if a['method']==name),''),
     frozen_source_threshold=t,dense_calls=k,dense_fraction=k/n,router_ndcg5=score,random_expected_ndcg5=randomE,
     router_minus_randomE=score-randomE,changed_vs_original=int(np.count_nonzero(decision!=original_route)),
     retrospective_target_matched_K=K,retrospective_matchedK_ndcg5=matched,
     target_positive_gain_queries=int((gain>1e-12).sum()),target_roc_auc=float(roc_auc_score((gain>1e-12).astype(int),p))))
   if name!='Router-11':
    # Preserve full detail for reproducible single-feature evaluation.
    for qid,prob,d in zip(df.query_id,p,decision):query_rows.append((dataset,name,qid,float(prob),int(d)))
  label=(gain>1e-12).astype(int)
  if label.min()==label.max():raise ValueError('AUC undefined: one label class')
  auc_rows.append(dict(dataset=dataset,rule='docid',queries=n,positive_gain_queries=int(label.sum()),
                       positive_fraction=float(label.mean()),roc_auc=float(roc_auc_score(label,probs['Router-11']))))
  if not args.skip_dense:
   qrels,qpath=load_qrels(root,dataset)
   if len(set(df.query_id)-set(qrels))>0:raise ValueError(f'{dataset}: missing qrels for {len(set(df.query_id)-set(qrels))} queries')
   dense_scores=[];bm_recomputed=[];hy_recomputed=[]
   for row in df.itertuples(index=False):
    rel=qrels[str(row.query_id)]
    bs=json.loads(row.bm25_top5);ds=json.loads(row.dense_top5);hs=json.loads(row.hybrid_top5)
    bm_recomputed.append(calc_ndcg(bs,rel));dense_scores.append(calc_ndcg(ds,rel));hy_recomputed.append(calc_ndcg(hs,rel))
   bm_err=float(np.max(np.abs(np.asarray(bm_recomputed)-bm)))
   hy_err=float(np.max(np.abs(np.asarray(hy_recomputed)-hy)))
   if bm_err>1e-5 or hy_err>1e-5:raise ValueError(f'{dataset}: qrels mismatch: bm_err={bm_err}, hybrid_err={hy_err}')
   dense_rows.append(dict(dataset=dataset,n=n,qrels_path=qpath,bm25_ndcg5=float(bm.mean()),
       dense_only_ndcg5=float(np.mean(dense_scores)),always_on_hybrid_ndcg5=float(hy.mean()),
       router11_ndcg5=obs_router,max_bm25_reproduction_error=bm_err,max_hybrid_reproduction_error=hy_err))
  print(f'{dataset}: Router AUC={auc_rows[-1]["roc_auc"]:.6f}, {label.sum()} positives, original K={K}')
 for filename,values in [('transfer_auc.csv',auc_rows),('dense_only.csv',dense_rows),('single_feature_transfer.csv',baseline_rows)]:
  pd.DataFrame(values).to_csv(out/filename,index=False)
 with (out/'single_feature_per_query.csv').open('w',encoding='utf-8',newline='') as f:
  writer=csv.writer(f);writer.writerow(['dataset','method','query_id','probability','frozen_dense']);writer.writerows(query_rows)
 print('Written:',out)

if __name__=='__main__':main()
