#!/usr/bin/env python3
"""BM25S-native BM25/Dense Router-11: source-only SciFact training and direct CPU evaluation.

Requires Python 3.10+, bm25s, beir, sentence-transformers, numpy, pandas,
scipy, scikit-learn. All training labels, features and threshold come from
BM25S and Dense-only retrieval on SciFact, NOT from the old rank_bm25-derived archive.

Conventions: Lucene BM25S (default explicit), no stemming/stopword removal;
regex-normalized lowercase text, RRF k=10 / input depth 5 / docid tie breaks.
Corpus embeddings computed once and excluded from online query latency.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

# Thread controls must precede numerical imports.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = os.getenv("NATIVE_ROUTER_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ['query_length','unique_terms','bm25_top1','bm25_top2',
            'bm25_margin','bm25_top5_mean','top1_query_coverage',
            'top5_query_coverage','top1_title_coverage','bm25_score_drop',
            'top5_document_diversity']
TOKEN_RE = re.compile(r'\b\w+\b', flags=re.UNICODE)
RRF_K = 10
TOP = 5
SEED = 20261109


def toks(s):
    return TOKEN_RE.findall((s or '').lower())


def ndcg(ranking, rel):
    gain = lambda x: 2 ** float(x) - 1
    dcg = sum(gain(rel.get(str(d), 0.0)) / np.log2(i + 2)
              for i, d in enumerate(ranking[:TOP]))
    ideal = sorted((float(v) for v in rel.values()), reverse=True)[:TOP]
    idcg = sum(gain(g) / np.log2(i + 2) for i, g in enumerate(ideal))
    return float(dcg / idcg) if idcg else 0.0


def fusion(bm_ids, dense_ids):
    scores = {}
    for listing in (bm_ids, dense_ids):
        for pos, docid in enumerate(listing, 1):
            scores[str(docid)] = scores.get(str(docid), 0.0) + 1.0 / (RRF_K + pos)
    return sorted(scores, key=lambda d: (-scores[d], d))[:TOP]


def features(qtokens, lexical_indices, lexical_scores, token_sets, title_sets):
    qset = set(qtokens)
    ids = [int(x) for x in lexical_indices]
    scores = [float(x) for x in lexical_scores]
    cov = [len(qset & token_sets[j]) / len(qset) if qset else 0.0 for j in ids]
    sims = []
    for i in range(TOP):
        for j in range(i + 1, TOP):
            a, b = token_sets[ids[i]], token_sets[ids[j]]
            sims.append(len(a & b) / len(a | b) if (a | b) else 0.0)
    return [float(len(qtokens)), float(len(qset)), scores[0], scores[1],
            scores[0] - scores[1], float(np.mean(scores)), cov[0],
            float(np.mean(cov)),
            len(qset & title_sets[ids[0]]) / len(qset) if qset else 0.0,
            scores[0] - scores[TOP - 1], 1.0 - float(np.mean(sims))]


def get_dataset(root, name, split, auto_download=False):
    from beir.datasets.data_loader import GenericDataLoader
    folder = root / 'datasets' / name
    if not (folder / 'corpus.jsonl').exists():
        if not auto_download:
            raise FileNotFoundError(f'Missing {folder / "corpus.jsonl"}; use --download to download BEIR datasets')
        from beir import util
        folder.parent.mkdir(parents=True, exist_ok=True)
        util.download_and_unzip(
            f'https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name.split("/")[0]}.zip',
            str(root / 'datasets'))
    docs, queries, qrels = GenericDataLoader(data_folder=str(folder)).load(split=split)
    qrels = {str(q): {str(d): float(v) for d, v in r.items()}
             for q, r in qrels.items()}
    docs = {str(k): v for k, v in docs.items()}
    queries = {str(k): v for k, v in queries.items()}
    return docs, queries, qrels


def model_factory():
    return make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=2000, class_weight='balanced', random_state=42))


class Engine:
    def __init__(self, docs, model_name, cache_dir, batch_size, no_cache=False):
        import bm25s
        from sentence_transformers import SentenceTransformer
        self.ids = list(docs)
        self.texts = [(docs[x].get('title', '') + ' ' + docs[x].get('text', '')).strip()
                      for x in self.ids]
        self.token_sets = [set(toks(t)) for t in self.texts]
        self.title_sets = [set(toks(docs[x].get('title', ''))) for x in self.ids]
        normalized = [' '.join(toks(t)) for t in self.texts]
        tic = time.perf_counter()
        self.bm25 = bm25s.BM25(method='lucene')
        self.bm25.index(bm25s.tokenize(normalized, stopwords=None, show_progress=False),
                        show_progress=False)
        self.index_build_s = time.perf_counter() - tic
        self.encoder = SentenceTransformer(model_name, device='cpu')
        self.encoder.max_seq_length = min(self.encoder.max_seq_length, 512)
        # No persistent cache unless content fingerprint and model match.
        digest = hashlib.sha256()
        digest.update(model_name.encode('utf-8'))
        for ident, content in zip(self.ids, self.texts):
            digest.update(ident.encode('utf-8')); digest.update(b'\0')
            digest.update(content.encode('utf-8')); digest.update(b'\0')
        cache_dir.mkdir(parents=True, exist_ok=True)
        f = cache_dir / ('emb_' + digest.hexdigest()[:24] + '.npy')
        tic = time.perf_counter()
        if f.exists() and not no_cache:
            self.emb = np.load(f, mmap_mode='r')
        else:
            self.emb = self.encoder.encode(self.texts, batch_size=batch_size,
                normalize_embeddings=True, show_progress_bar=True,
                convert_to_numpy=True).astype(np.float32)
            if not no_cache: np.save(f, self.emb)
        self.embedding_prepare_s = time.perf_counter() - tic
        if len(self.emb) != len(self.ids):
            raise RuntimeError('Embedding cache length mismatch')
        self.encoder.encode(['warmup'], normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False)
        self.lexical(['warmup'])
        self.dense('warmup')

    def lexical(self, qt):
        import bm25s
        query = ' '.join(qt)
        query_tokens = bm25s.tokenize([query], stopwords=None, show_progress=False)
        inds, scores = self.bm25.retrieve(query_tokens, k=TOP, show_progress=False)
        ix = np.asarray(inds[0], dtype=int)
        sc = np.asarray(scores[0], dtype=float)
        # BM25S retrieves top-5; deterministic secondary sorting within returned set.
        order = sorted(range(len(ix)), key=lambda j: (-float(sc[j]), self.ids[int(ix[j])]))
        return ix[order], sc[order]

    def dense(self, query):
        qemb = self.encoder.encode([query], normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False)[0]
        sims = np.asarray(self.emb @ qemb, dtype=np.float32)
        # Stable doc index order only for exact score ties; ID ordering documented.
        ix = np.argpartition(-sims, min(TOP, len(sims) - 1))[:TOP]
        ix = sorted(ix, key=lambda j: (-float(sims[j]), self.ids[int(j)]))
        return [self.ids[int(j)] for j in ix]


def collect(engine, queries, qrels, qids, router=None, threshold=None,
            benchmark=False, repeat=0):
    rows = []
    for n, qid in enumerate(qids, 1):
        query = queries[qid]
        start = time.perf_counter_ns()
        qt = toks(query)
        inds, scores = engine.lexical(qt)
        lexical_end = time.perf_counter_ns()
        vals = features(qt, inds, scores, engine.token_sets, engine.title_sets)
        feat_end = time.perf_counter_ns()
        p = float(router.predict_proba(np.asarray(vals).reshape(1, -1))[0, 1]) if router else None
        infer_end = time.perf_counter_ns()
        d = int(p >= threshold) if p is not None else 1
        dense_list = engine.dense(query) if d else []
        dense_end = time.perf_counter_ns()
        b_list = [engine.ids[int(j)] for j in inds]
        h_list = fusion(b_list, dense_list) if d else b_list
        end = time.perf_counter_ns()
        row = {'query_id': qid, 'router_dense': d, 'probability': p,
               'bm25_ndcg5': ndcg(b_list, qrels[qid]),
               'policy_ndcg5': ndcg(h_list, qrels[qid]),
               'bm25_top5': json.dumps(b_list),
               'dense_top5': json.dumps(dense_list) if d else '',
               'features': json.dumps(vals), 'repeat': repeat,
               'lexical_ms': (lexical_end - start) / 1e6,
               'feature_ms': (feat_end - lexical_end) / 1e6,
               'router_ms': (infer_end - feat_end) / 1e6,
               'dense_ms': (dense_end - infer_end) / 1e6,
               'fusion_ms': (end - dense_end) / 1e6,
               'total_ms': (end - start) / 1e6}
        rows.append(row)
        if not benchmark and n % 200 == 0:
            print(f'    {n}/{len(qids)}', flush=True)
    return pd.DataFrame(rows)


def labels_on_source(engine, queries, qrels, qids, out):
    allrows = []
    for n, qid in enumerate(qids, 1):
        qt = toks(queries[qid])
        ix, scores = engine.lexical(qt)
        bm_ids = [engine.ids[int(j)] for j in ix]
        dense_ids = engine.dense(queries[qid])
        b = ndcg(bm_ids, qrels[qid]); h = ndcg(dense_ids, qrels[qid])
        g = h - b
        row = {'query_id': qid, 'bm25_ndcg5': b, 'dense_ndcg5': h,
               'gain': g, 'label': int(g > 1e-12),
               'features': json.dumps(features(qt, ix, scores, engine.token_sets, engine.title_sets)),
               'bm25_top5': json.dumps(bm_ids), 'dense_top5': json.dumps(dense_ids)}
        allrows.append(row)
        if n % 100 == 0:
            print(f'    SciFact train {n}/{len(qids)}', flush=True)
    df = pd.DataFrame(allrows)
    df.to_csv(out / 'scifact_sparse_dense_training_queries.csv', index=False)
    return df


def fit_source(df, out):
    X = np.vstack(df.features.map(json.loads).values)
    y = df.label.to_numpy(dtype=int)
    if y.min() == y.max():
        raise RuntimeError('SciFact has only one label; cannot fit logistic router')
    oof = np.empty(len(y), dtype=float)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tr, te in cv.split(X, y):
        m = model_factory(); m.fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
    threshold = float(np.quantile(oof, 0.5))
    model = model_factory(); model.fit(X, y)
    auc = roc_auc_score(y, oof)
    pd.DataFrame({'query_id': df.query_id, 'label': y, 'oof_probability': oof}).to_csv(
        out / 'scifact_oof.csv', index=False)
    return model, threshold, float(auc), int(y.sum())


def fit_margin_source(df):
    # One-feature logistic baseline, calibrated exclusively on SciFact.
    X=np.vstack(df.features.map(json.loads).values)[:, [4]]
    y=df.label.to_numpy(dtype=int)
    oof=np.empty(len(y),dtype=float)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    for tr,ho in cv.split(X,y):
        model=model_factory();model.fit(X[tr],y[tr]);oof[ho]=model.predict_proba(X[ho])[:,1]
    threshold=float(np.quantile(oof,.5))
    model=model_factory();model.fit(X,y)
    return model,threshold,float(roc_auc_score(y,oof))


def quality_eval(engine, queries, qrels, qids, model, threshold, margin_model, margin_threshold, out, key, draws, seed):
    records = []
    for n, qid in enumerate(qids, 1):
        qt = toks(queries[qid]); inds, sc = engine.lexical(qt)
        ids = [engine.ids[int(j)] for j in inds]
        vals = features(qt, inds, sc, engine.token_sets, engine.title_sets)
        prob = float(model.predict_proba(np.asarray(vals).reshape(1, -1))[0, 1])
        dd = engine.dense(queries[qid]); rr = fusion(ids, dd)
        b = ndcg(ids, qrels[qid]); h = ndcg(rr, qrels[qid]); dense_score = ndcg(dd, qrels[qid])
        choose = int(prob >= threshold)
        margin_prob=float(margin_model.predict_proba(np.asarray([vals[4]]).reshape(1,-1))[0,1])
        margin_choose=int(margin_prob >= margin_threshold)
        records.append({'query_id':qid, 'bm25_ndcg5':b, 'hybrid_ndcg5':h,
                        'dense_ndcg5':dense_score, 'router_probability':prob,
                        'router_dense':choose,'router_ndcg5': dense_score if choose else b,
                        'dense_gain':dense_score-b,
                        'margin_probability':margin_prob,'margin_dense':margin_choose,
                        'margin_ndcg5':dense_score if margin_choose else b,
                        'bm25_top5':json.dumps(ids),
                        'dense_top5':json.dumps(dd), 'hybrid_top5':json.dumps(rr),
                        'features':json.dumps(vals)})
        if n%200==0:print(f'    {key} quality {n}/{len(qids)}', flush=True)
    df = pd.DataFrame(records)
    df.to_csv(out / (key + '_native_per_query.csv'), index=False)
    n=len(df);k=int(df.router_dense.sum());gain=df.dense_gain.to_numpy(dtype=float)
    b=df.bm25_ndcg5.to_numpy(dtype=float); router=df.router_ndcg5.mean()
    expected=float(b.mean()+k/n*gain.mean())
    rng=np.random.default_rng(seed)
    exceeds=0
    for _ in range(draws):
        ix=rng.choice(n,size=k,replace=False)
        x=float(b.mean()+gain[ix].sum()/n)
        if x >= router-1e-14: exceeds+=1
    raw_p=(1+exceeds)/(draws+1)
    y=(gain>1e-12).astype(int)
    auc=float(roc_auc_score(y,df.router_probability)) if np.unique(y).size==2 else float('nan')
    return {'dataset':key,'N':n,'K':k,'threshold_source':threshold,
            'bm25_ndcg5':float(b.mean()),'dense_only_ndcg5':float(df.dense_ndcg5.mean()),
            'hybrid_ndcg5':float(df.hybrid_ndcg5.mean()),'router_ndcg5':float(router),
            'random_expected_ndcg5':expected,'router_minus_random':float(router-expected),
            'router_minus_hybrid':float(router-df.hybrid_ndcg5.mean()),
            'router_minus_dense_only':float(router-df.dense_ndcg5.mean()),
            'margin_source_K':int(df.margin_dense.sum()),
            'margin_source_ndcg5':float(df.margin_ndcg5.mean()),
            'auc_positive_gain':auc,'one_sided_random_p':float(raw_p),'random_exceed':int(exceeds)}


def bench_policy(engine, queries, qrels, qids, model, threshold, margin_model, margin_threshold, out, key, runs, seed):
    """Time four fully executed routes; Dense-only skips lexical retrieval entirely.

    Timings exclude corpus indexing and doc embedding preparation, include online
    dense encoding/scoring, BM25 query retrieval, feature extraction and inference.
    Route selection is source-trained and not tuned to target data.
    """
    modes = ['BM25S_only', 'Dense_only', 'Hybrid_always', 'Router_BM25_Dense', 'Margin_BM25_Dense']
    stats, components = [], []
    for run in range(runs):
        order = list(qids)
        np.random.default_rng(seed + run).shuffle(order)
        mode_order = modes[run % len(modes):] + modes[:run % len(modes)]
        for system in mode_order:
            total_ms = []
            dense_count = 0
            batch_start = time.perf_counter_ns()
            for qid in order:
                q = queries[qid]
                start = time.perf_counter_ns()
                if system == 'Dense_only':
                    # Dense-only should not pay lexical retrieval or router overhead.
                    t_bm = t_feat = t_inf = start
                    dd = engine.dense(q)
                    dense_count += 1
                    t_dense = time.perf_counter_ns()
                    t_end = t_dense
                else:
                    qt = toks(q)
                    ix, sc = engine.lexical(qt)
                    t_bm = time.perf_counter_ns()
                    go = system == 'Hybrid_always'
                    if system in ('Router_BM25_Dense','Margin_BM25_Dense'):
                        fv = features(qt, ix, sc, engine.token_sets, engine.title_sets)
                        t_feat = time.perf_counter_ns()
                        if system == 'Router_BM25_Dense':
                            prob = float(model.predict_proba(np.asarray(fv).reshape(1,-1))[0,1])
                            go = prob >= threshold
                        else:
                            prob = float(margin_model.predict_proba(np.asarray([fv[4]]).reshape(1,-1))[0,1])
                            go = prob >= margin_threshold
                    else:
                        t_feat = t_bm
                    t_inf = time.perf_counter_ns()
                    dense_count += int(go)
                    dd = engine.dense(q) if go else []
                    t_dense = time.perf_counter_ns()
                    if system == 'Hybrid_always':
                        _ = fusion([engine.ids[int(j)] for j in ix], dd)
                    # Native router chooses Dense-only when go is True;
                    # no fusion is executed in that branch.
                    t_end = time.perf_counter_ns()
                elapsed = (t_end-start)/1e6
                total_ms.append(elapsed)
                components.append({'dataset':key,'run':run+1,'system':system,
                    'query_id':qid,'dense_called':int(system=='Dense_only' or (system!='Dense_only' and go)),
                    'lexical_ms':(t_bm-start)/1e6,
                    'feature_ms':(t_feat-t_bm)/1e6,
                    'router_infer_ms':(t_inf-t_feat)/1e6,
                    'dense_ms':(t_dense-t_inf)/1e6,
                    'postprocess_ms':(t_end-t_dense)/1e6,
                    'total_ms':elapsed})
            batch_ms = (time.perf_counter_ns()-batch_start)/1e6
            a = np.asarray(total_ms)
            stats.append({'dataset':key,'run':run+1,'system':system,
                'mean_ms':float(a.mean()),'p50_ms':float(np.quantile(a,.5)),
                'p95_ms':float(np.quantile(a,.95)),
                'p99_ms':float(np.quantile(a,.99)),
                'K':dense_count,'batch_wall_ms':batch_ms})
            print('    timing', key, 'run',run+1,system,'mean_ms',round(stats[-1]['mean_ms'],3),flush=True)
    runs_df=pd.DataFrame(stats)
    runs_df.to_csv(out/(key+'_direct_latency_per_run.csv'),index=False)
    pd.DataFrame(components).to_csv(out/(key+'_direct_latency_components_per_query.csv'),index=False)
    a=runs_df.groupby('system').mean(numeric_only=True)
    h=float(a.loc['Hybrid_always','mean_ms'])
    r=float(a.loc['Router_BM25_Dense','mean_ms'])
    return {'dataset':key,'hybrid_mean_ms':h,'router_mean_ms':r,
            'bm25s_mean_ms':float(a.loc['BM25S_only','mean_ms']),
            'dense_only_mean_ms':float(a.loc['Dense_only','mean_ms']),
            'margin_mean_ms':float(a.loc['Margin_BM25_Dense','mean_ms']),
            'margin_K_measured':int(a.loc['Margin_BM25_Dense','K']),
            'router_saving_vs_hybrid_pct':100*(h-r)/h,
            'router_saving_vs_dense_only_pct':100*(float(a.loc['Dense_only','mean_ms'])-r)/float(a.loc['Dense_only','mean_ms']),
            'runs':runs,'router_K_measured':int(a.loc['Router_BM25_Dense','K'])}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path,default=Path('.'))
    ap.add_argument('--runs',type=int,default=5)
    ap.add_argument('--draws',type=int,default=50000)
    ap.add_argument('--batch-size',type=int,default=32)
    ap.add_argument('--model',default='sentence-transformers/all-MiniLM-L6-v2')
    ap.add_argument('--download',action='store_true')
    ap.add_argument('--no-embedding-cache',action='store_true')
    ap.add_argument('--skip-latency',action='store_true')
    ap.add_argument('--seed',type=int,default=SEED)
    args=ap.parse_args()
    if args.runs<1 or args.draws<1:ap.error('--runs and --draws must be positive')
    root=args.root.resolve()
    out=root/'bm25s_native_sparse_dense_results';out.mkdir(parents=True,exist_ok=True)
    meta={'python':sys.version, 'platform':platform.platform(),'cpu_count':os.cpu_count(),
          'threads_env':{k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
          'model':args.model,'bm25s_method':'lucene','rrf_k':RRF_K,'topk':TOP,
          'runs':args.runs,'random_draws':args.draws,'seed':args.seed,
          'training_split':'SciFact train ONLY',
          'threshold_definition':'OOF median on SciFact (frozen before target evaluation)',
          'labels':'Dense-only nDCG@5 > native BM25S-only nDCG@5',
          'timing':'CPU warmed; corpus encoding and index creation excluded; four actually executed routes, including Dense-only without BM25S and Router inference on sparse route', 'experiment':'BM25S vs Dense-only source-trained Router-11'}
    import bm25s, sklearn, sentence_transformers
    meta['versions']={'bm25s':getattr(bm25s,'__version__','unknown'),
                      'numpy':np.__version__,'sklearn':sklearn.__version__,
                      'sentence_transformers':getattr(sentence_transformers,'__version__','unknown')}
    print('Loading SciFact TRAIN to learn BM25S/Dense-only routing...',flush=True)
    docs,queries,qrels=get_dataset(root,'scifact','train',args.download)
    # Compare against the same 647 source queries used by original work.
    ref_file=root/'data'/'scifact'/'router_train_enriched.csv'
    if not ref_file.exists():raise FileNotFoundError(f'Missing {ref_file}')
    ref=pd.read_csv(ref_file,dtype={'query_id':str})
    original=set(ref.loc[ref['split'].eq('train'),'query_id'].astype(str))
    if len(original)!=647:raise RuntimeError(f'Expected 647 SciFact train IDs, found {len(original)}')
    if not original.issubset(qrels) or not original.issubset(queries):
        raise RuntimeError('SciFact query IDs differ from original archived source. Do NOT silently use different training set.')
    qids=sorted(original)
    cache=root/'bm25s_native_cache'
    source_engine=Engine(docs,args.model,cache,args.batch_size,args.no_embedding_cache)
    training=labels_on_source(source_engine,queries,qrels,qids,out)
    model,threshold,oof_auc,positives=fit_source(training,out)
    margin_model,margin_threshold,margin_auc=fit_margin_source(training)
    print(f'SciFact-native labels {positives}/{len(training)}; OOF AUC={oof_auc:.6f}; threshold={threshold:.9f}; margin threshold={margin_threshold:.9f}',flush=True)
    meta['scifact_source']={'N':len(training),'positives':positives,
                            'oof_auc':oof_auc,'threshold':threshold,
                            'margin_oof_auc':margin_auc,'margin_threshold':margin_threshold,
                            'lexical_index_s':source_engine.index_build_s,
                            'embedding_prepare_s':source_engine.embedding_prepare_s}
    results=[];times=[]
    for name,key in [('scidocs','SCIDOCS'),('cqadupstack/android','Android')]:
        print('Loading',key,flush=True)
        # CQADupstack Android lives inside the cqadupstack extracted folder.
        td,tq,tr=get_dataset(root,name,'test',args.download)
        qids=sorted(tr)
        engine=Engine(td,args.model,cache,args.batch_size,args.no_embedding_cache)
        results.append(quality_eval(engine,tq,tr,qids,model,threshold,margin_model,margin_threshold,out,key,args.draws,args.seed))
        meta[key]={'N':len(qids),'index_build_s':engine.index_build_s,
                   'embedding_prepare_s':engine.embedding_prepare_s}
        if not args.skip_latency:
            times.append(bench_policy(engine,tq,tr,qids,model,threshold,margin_model,margin_threshold,out,key,args.runs,args.seed))
        del engine
    stats=pd.DataFrame(results)
    for item in results:
        per=pd.read_csv(out/(item['dataset']+'_native_per_query.csv'))
        assert len(per)==item['N']
        assert int(per.router_dense.sum())==item['K']
        assert abs(float(per.router_ndcg5.mean())-item['router_ndcg5'])<1e-10
    p=stats.one_sided_random_p.to_numpy(dtype=float)
    order=np.argsort(p);adj=np.zeros(len(p));running=0.0
    for rank,i in enumerate(order):
        running=max(running,(len(p)-rank)*p[i]);adj[i]=min(1.0,running)
    stats['holm_p_two_datasets']=adj
    stats.to_csv(out/'native_effectiveness_summary.csv',index=False)
    if times:pd.DataFrame(times).to_csv(out/'native_latency_summary.csv',index=False)
    (out/'protocol.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
    print('\n== NATIVE EFFECTIVENESS ==\n',stats.to_string(index=False))
    if times:print('\n== DIRECT CPU LATENCY ==\n',pd.DataFrame(times).to_string(index=False))
    print('\nOutput directory:',out)
    print('CAVEAT: exploratory new engine/protocol; do not directly combine p-values with old tests.')

if __name__=='__main__':main()
