#!/usr/bin/env python3
"""Post-hoc SciFact label-tie retraining / cross-domain transfer audit.

Re-train three logistic Router-11 models, changing ONLY the SciFact label
(document ID, BM25-priority, or dense-priority RRF tie breaking).

Required local files:
  data/scifact/router_train_enriched.csv
  scifact_tie_results/per_query_validation_and_sensitivity.csv
  results/scidocs_per_query.csv
  results/cqadupstack_android_per_query.csv
  rrf_tie_results/per_query.csv

Do not interpret this as a preregistered or causal test. The frozen source
threshold is selected only from 5-fold SciFact out-of-fold probabilities.
No targets are used to fit the model or select its threshold. Matched K is
reported separately as retrospective budget normalization, NOT deployment.
"""
import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ['query_length','unique_terms','bm25_top1','bm25_top2','bm25_margin','bm25_top5_mean',
            'top1_query_coverage','top5_query_coverage','top1_title_coverage',
            'bm25_score_drop','top5_document_diversity']
RULES = ('docid','bm25','dense')
DATASETS = {'SCIDOCS':'scidocs_per_query.csv', 'Android':'cqadupstack_android_per_query.csv'}
REFERENCE = {'SCIDOCS':(1000,654,0.152971), 'Android':(699,227,0.415085)}
EXPECTED_SOURCE_THRESHOLD = 0.4994615425


def model_factory():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000,class_weight='balanced',random_state=42))


def exact_random_mean(bm, hy, k):
    return float(np.mean(bm) + (k/len(bm))*np.mean(hy-bm))


def prepare_features(raw, dataset):
    if 'features' not in raw:
        raise ValueError(f'{dataset}: archived target file lacks features JSON column')
    vals=[]
    for qid, val in zip(raw.query_id,raw.features):
        try:
            x=json.loads(val) if isinstance(val,str) else val
        except json.JSONDecodeError:
            x=ast.literal_eval(val)
        if len(x)!=len(FEATURES):
            raise ValueError(f'{dataset} query {qid}: expected 11 features, got {len(x)}')
        vals.append(np.asarray(x,dtype=float))
    X=np.vstack(vals)
    if not np.isfinite(X).all():raise ValueError(f'{dataset}: nonfinite feature values')
    return X


def validate_train(root):
    train=pd.read_csv(root/'data/scifact/router_train_enriched.csv',dtype={'query_id':str},encoding='utf-8-sig')
    labels=pd.read_csv(root/'scifact_tie_results/per_query_validation_and_sensitivity.csv',
                       dtype={'query_id':str},encoding='utf-8-sig')
    if train.query_id.duplicated().any() or labels.query_id.duplicated().any():
        raise ValueError('Duplicate SciFact query IDs')
    train=train.loc[train['split'].eq('train')].copy()
    if len(train)!=647:raise ValueError(f'SciFact train sample count {len(train)} != 647')
    cols=['query_id','archived_label','bm25_label','dense_label','docid_label','hybrid_abs_error','bm25_abs_error']
    missing=set(cols)-set(labels)
    if missing:raise ValueError(f'SciFact label file missing {missing}')
    train=train.merge(labels[cols],on='query_id',how='left',validate='one_to_one',indicator=True)
    if not train['_merge'].eq('both').all():raise ValueError('Some source labels are missing after query-ID join')
    if not np.allclose(train['hybrid_helpful'],train['archived_label']):
        raise ValueError('SciFact archived labels not aligned')
    if not np.array_equal(train['docid_label'].astype(int),train['hybrid_helpful'].astype(int)):
        raise ValueError('Original SciFact labels not validated')
    if max(float(train.hybrid_abs_error.max()),float(train.bm25_abs_error.max()))>1e-5:
        raise ValueError('SciFact reconstruction mismatch: stop before retraining')
    X=train[FEATURES].to_numpy(float)
    if not np.isfinite(X).all():raise ValueError('Non-finite training features')
    y={r:train[f'{r}_label'].to_numpy(dtype=int) for r in RULES}
    for r in RULES:
        if not np.isin(y[r],[0,1]).all():raise ValueError(f'Nonbinary labels {r}')
    if (len(y['docid']),int(y['docid'].sum()))!=(647,134):
        raise ValueError('Unexpected original class counts')
    return X,y,train


def train_models(X, ys):
    trained={}
    for rule in RULES:
        y=ys[rule]
        oof=np.full(len(y),np.nan)
        splits=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
        for itr,iva in splits.split(X,y):
            model=model_factory()
            model.fit(X[itr],y[itr])
            oof[iva]=model.predict_proba(X[iva])[:,1]
        if not np.isfinite(oof).all():raise RuntimeError(f'Incomplete OOF predictions {rule}')
        threshold=float(np.quantile(oof,0.5))
        final=model_factory(); final.fit(X,y)
        trained[rule]={'model':final,'threshold':threshold,'oof':oof,'labels':y}
    err=abs(trained['docid']['threshold']-EXPECTED_SOURCE_THRESHOLD)
    if err>1e-7:
        raise ValueError(f'Original OOF threshold does not reproduce: got {trained["docid"]["threshold"]:.12g}; expected {EXPECTED_SOURCE_THRESHOLD:.12g}. Check training file and scikit-learn versions.')
    return trained


def validate_target(root):
    audit=pd.read_csv(root/'rrf_tie_results/per_query.csv',dtype={'query_id':str},encoding='utf-8-sig')
    required={'dataset','query_id','bm25_ndcg5','router11_dense'}|{f'hybrid_{r}_ndcg5' for r in RULES}
    if required-set(audit):raise ValueError(f'Target RRF audit missing columns {required-set(audit)}')
    target={}
    for dataset,filename in DATASETS.items():
        raw=pd.read_csv(root/'results'/filename,dtype={'query_id':str},encoding='utf-8-sig')
        a=audit.loc[audit.dataset.eq(dataset)].copy()
        if raw.query_id.duplicated().any() or a.query_id.duplicated().any():
            raise ValueError(f'Duplicate {dataset} query IDs')
        if set(raw.query_id)!=set(a.query_id):
            raise ValueError(f'{dataset}: RRF audit query IDs not equal to archive')
        a=raw[['query_id']].merge(a,on='query_id',how='left',validate='one_to_one')
        if len(raw)!=REFERENCE[dataset][0]:raise ValueError(f'{dataset}: wrong query count')
        if not np.allclose(raw.bm25_ndcg5.to_numpy(float),a.bm25_ndcg5.to_numpy(float),atol=1e-8):
            raise ValueError(f'{dataset}: BM25 values mismatch')
        if not np.allclose(raw.hybrid_ndcg5.to_numpy(float),a.hybrid_docid_ndcg5.to_numpy(float),atol=1e-8):
            raise ValueError(f'{dataset}: Hybrid values mismatch')
        if int(raw.router11_dense.sum())!=REFERENCE[dataset][1] or not np.array_equal(
            raw.router11_dense.to_numpy(int),a.router11_dense.to_numpy(int)):
            raise ValueError(f'{dataset}: original router calls mismatch')
        orig=np.where(raw.router11_dense.to_numpy(int),raw.hybrid_ndcg5.to_numpy(float),raw.bm25_ndcg5.to_numpy(float)).mean()
        if abs(orig-REFERENCE[dataset][2])>1e-5:raise ValueError(f'{dataset}: original routed nDCG mismatch')
        target[dataset]=(raw,a,prepare_features(raw,dataset))
    return target


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('.'))
    ap.add_argument('--outdir',type=Path,default=Path('scifact_tie_results/retrained_router'))
    ap.add_argument('--draws',type=int,default=50000)
    ap.add_argument('--seed',type=int,default=20261109)
    args=ap.parse_args()
    root=args.root.resolve()
    out=(args.outdir if args.outdir.is_absolute() else root/args.outdir).resolve()
    out.mkdir(parents=True,exist_ok=True)
    X,y,train=validate_train(root)
    models=train_models(X,y)
    targets=validate_target(root)
    training=[]; transfer=[]; queryrows=[]
    for rule in RULES:
        fit=models[rule]
        training.append({'rule':rule,'n':len(y[rule]),'positive':int(y[rule].sum()),
            'changed_labels_vs_original':int(np.count_nonzero(y[rule]!=y['docid'])),
            'oof_median_threshold':fit['threshold'],
            'oof_auc':float(__import__('sklearn.metrics',fromlist=['roc_auc_score']).roc_auc_score(y[rule],fit['oof']))})
    for dataset,(raw,a,Xtarget) in targets.items():
        bm=a.bm25_ndcg5.to_numpy(float)
        n=len(a); original_calls=raw.router11_dense.to_numpy(int)
        trained_probs={r:models[r]['model'].predict_proba(Xtarget)[:,1] for r in RULES}
        if 'router11_probability' in raw:
            difference=np.max(np.abs(trained_probs['docid']-raw.router11_probability.to_numpy(float)))
            if difference>1e-6:
                raise ValueError(f'{dataset}: ORIGINAL trained probabilities disagree with archive; max diff {difference:.9g}. Check feature order, input, library versions.')
        original_pred=(trained_probs['docid']>=models['docid']['threshold']).astype(int)
        if not np.array_equal(original_pred,original_calls):
            raise ValueError(f'{dataset}: ORIGINAL retrained decisions disagree with archive ({np.count_nonzero(original_pred!=original_calls)} queries).')
        for rule in RULES:
            hybrid=a[f'hybrid_{rule}_ndcg5'].to_numpy(float)
            gain=hybrid-bm
            prob=trained_probs[rule]; threshold=models[rule]['threshold']
            calls=(prob>=threshold).astype(int)
            k=int(calls.sum())
            score=float(bm.mean()+gain[calls==1].sum()/n)
            expectation=exact_random_mean(bm,hybrid,k)
            # Additional retrospective K-matched cross-model allocation (not online-deployable).
            kref=REFERENCE[dataset][1]
            topidx=np.argsort(-prob,kind='stable')[:kref]
            matched_score=float(bm.mean()+gain[topidx].sum()/n)
            matched_rand=exact_random_mean(bm,hybrid,kref)
            rng=np.random.default_rng(args.seed)
            exceeds=0
            for _ in range(args.draws):
                selected=rng.choice(n,size=k,replace=False)
                randscore=float(bm.mean()+gain[selected].sum()/n)
                if randscore>=score-1e-14:exceeds+=1
            p=(exceeds+1)/(args.draws+1)
            transfer.append({'dataset':dataset,'rule':rule,'n':n,'source_threshold':threshold,
                'positive_source_labels':int(y[rule].sum()),'target_dense_calls':k,
                'target_dense_fraction':k/n,'changed_calls_vs_original_router':int(np.count_nonzero(calls!=original_calls)),
                'bm25_ndcg5':float(bm.mean()),'hybrid_ndcg5':float(hybrid.mean()),
                'router_ndcg5':score,'random_exact_expected':expectation,
                'router_minus_random':score-expectation,'random_p_one_sided':p,
                'exceed_draws':exceeds,'draws':args.draws,
                'matched_original_k':kref,'matched_k_router_ndcg5':matched_score,
                'matched_k_minus_random':matched_score-matched_rand,
                'analysis_status':'post-hoc; retrained source labels; source-only OOF threshold'})
            for i,qid in enumerate(raw.query_id.astype(str)):
                queryrows.append({'dataset':dataset,'rule':rule,'query_id':qid,'probability':float(prob[i]),
                    'source_oof_threshold':threshold,'routed_dense':int(calls[i]),
                    'original_routed_dense':int(original_calls[i]),
                    'bm25_ndcg5':float(bm[i]),'hybrid_variant_ndcg5':float(hybrid[i]),
                    'routed_ndcg5':float(hybrid[i] if calls[i] else bm[i])})
            print(f'{dataset:7s} {rule:5s} source positives={y[rule].sum():3d} '
                  f'thr={threshold:.9f} K={k:3d}/{n} switches={np.count_nonzero(calls!=original_calls):3d} '
                  f'router={score:.6f} diff={score-expectation:+.6f} p={p:.6f}')
    tr=pd.DataFrame(transfer)
    # Exploratory family is six cross-domain/rule tests. Recomputed Holm adjustment.
    pvals=tr.random_p_one_sided.to_numpy()
    order=np.argsort(pvals,kind='stable')
    adj=np.empty(len(pvals))
    running=0.
    for j,idx in enumerate(order):
        running=max(running,(len(pvals)-j)*pvals[idx]);adj[idx]=min(1.,running)
    tr['holm_p_across_six']=adj
    pd.DataFrame(training).to_csv(out/'training_summary.csv',index=False,float_format='%.12g')
    tr.to_csv(out/'transfer_summary.csv',index=False,float_format='%.12g')
    pd.DataFrame(queryrows).to_csv(out/'transfer_per_query.csv',index=False,float_format='%.12g')
    pd.DataFrame({'query_id':train.query_id,
      **{f'{r}_source_label':y[r] for r in RULES},
      **{f'{r}_oof_probability':models[r]['oof'] for r in RULES}}).to_csv(
          out/'training_oof_per_query.csv',index=False,float_format='%.12g')
    print('\nSaved:',out)
    print('NOTE: model training and statistical tests are post-hoc exploratory; no target labels used to fit model.')

if __name__=='__main__':
    main()
