#!/usr/bin/env python3
"""SciFact train-label sensitivity to RRF tie breaking.

Reconstructs source retrieval rankings; validates against archived nDCG first.
Does not claim that the regenerated retrieval is identical without validation.
"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

RULES = ('docid', 'bm25', 'dense')

def tokens(s):
    return re.findall(r'\b\w+\b', (s or '').lower())

def metric(ranking, rel):
    ideal = sorted([float(v) for v in rel.values()], reverse=True)[:5]
    def dcg(x):
        return sum((2.0 ** g - 1.0) / np.log2(i + 2.0) for i, g in enumerate(x))
    denom = dcg(ideal)
    return dcg([float(rel.get(x, 0)) for x in ranking[:5]]) / denom if denom else 0.0

def fusion(b, d, rule):
    bindex, dindex = ({doc: j for j, doc in enumerate(seq)} for seq in (b, d))
    scores = {}
    for seq in (b, d):
        for i, doc in enumerate(seq, 1):
            scores[doc] = scores.get(doc, 0.0) + 1.0/(10+i)
    absent = 1000000
    def key(doc):
        extra = (doc,) if rule == 'docid' else ((bindex.get(doc, absent), doc) if rule == 'bm25' else (dindex.get(doc, absent), doc))
        return (-scores[doc], extra)
    ordered = sorted(scores, key=key)
    ties = any(abs(scores[ordered[i]]-scores[ordered[i+1]]) < 1e-13 for i in range(min(4,len(ordered)-1)))
    boundary = len(ordered)>5 and abs(scores[ordered[4]]-scores[ordered[5]]) < 1e-13
    return ordered[:5], bool(ties or boundary), bool(boundary)

def to_json_native(value):
    """Convert NumPy scalars/arrays to JSON-safe Python values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'Cannot serialize {type(value).__name__}')

def json_dumps(value, **kwargs):
    return json.dumps(value, default=to_json_native, **kwargs)

def write_csv(path, rows):
    if not rows:
        return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('.'))
    ap.add_argument('--datasets-dir',type=Path,default=Path('datasets'))
    ap.add_argument('--output-dir',type=Path,default=Path('scifact_tie_results'))
    ap.add_argument('--batch-size',type=int,default=32)
    ap.add_argument('--tolerance',type=float,default=1e-5,help='Maximum absolute per-query difference for BOTH original BM25 and Hybrid nDCG; fail closed.')
    args=ap.parse_args()
    root=args.root.resolve()
    dset=args.datasets_dir if args.datasets_dir.is_absolute() else root/args.datasets_dir
    out=args.output_dir if args.output_dir.is_absolute() else root/args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    training=root/'data/scifact/router_train_enriched.csv'
    if not training.exists():
        ap.error(f'Missing {training}. Download the original archived training CSV from the project GitHub repository.')
    with training.open(encoding='utf-8-sig',newline='') as f:
        all_rows=list(csv.DictReader(f))
    rows=[x for x in all_rows if x['split'].strip().lower()=='train']
    if len(rows)!=647:
        raise RuntimeError(f'Expected 647 train rows, got {len(rows)}')
    if len({r['query_id'] for r in rows})!=647:
        raise RuntimeError('Nonunique SciFact train query IDs')
    try:
        from beir.datasets.data_loader import GenericDataLoader
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise SystemExit('Install prerequisites: pip install beir rank-bm25 sentence-transformers numpy\n'+str(e))
    folder=dset/'scifact'
    if not (folder/'corpus.jsonl').exists() or not (folder/'qrels'/'train.tsv').exists():
        raise FileNotFoundError(f'Need BEIR SciFact train split: {folder}/corpus.jsonl and qrels/train.tsv. Download official scifact.zip.')
    corpus, queries, qrels = GenericDataLoader(data_folder=str(folder)).load(split='train')
    missing=[r['query_id'] for r in rows if r['query_id'] not in queries or r['query_id'] not in qrels]
    if missing:
        raise ValueError(f'{len(missing)} archived training IDs missing from BEIR train queries/qrels. Examples: {missing[:8]}. Do not substitute test split!')
    ids=list(corpus)
    texts=[(corpus[d].get('title','')+' '+corpus[d].get('text','')).strip() for d in ids]
    bm25=BM25Okapi([tokens(t) for t in texts])
    print('Encoding',len(ids),'SciFact corpus documents; this recreates dense retrieval, not a new model training.',flush=True)
    encoder=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu')
    emb=encoder.encode(texts,batch_size=args.batch_size,normalize_embeddings=True,show_progress_bar=True,convert_to_numpy=True)
    records=[]
    for i,row in enumerate(rows,1):
        qid=row['query_id']; query=queries[qid]
        bscore=bm25.get_scores(tokens(query)); bidx=np.argsort(-bscore)[:5]
        btop=[ids[int(j)] for j in bidx]
        qvec=encoder.encode([query],normalize_embeddings=True,convert_to_numpy=True)[0]
        didx=np.argsort(-(emb@qvec))[:5]
        dtop=[ids[int(j)] for j in didx]
        original_bm25=metric(btop,qrels[qid]); old_bm25=float(row['bm25_ndcg'])
        rec={'query_id':qid,'bm25_top5':json.dumps(btop),'dense_top5':json.dumps(dtop),
             'archived_bm25':old_bm25,'recomputed_bm25':original_bm25,
             'bm25_abs_error':abs(original_bm25-old_bm25),
             'archived_hybrid':float(row['hybrid_ndcg']),
             'archived_label':int(row['hybrid_helpful'])}
        for rule in RULES:
            top,anytie,boundary=fusion(btop,dtop,rule)
            score=metric(top,qrels[qid]);gain=score-original_bm25
            rec[rule+'_hybrid']=score;rec[rule+'_gain']=gain;rec[rule+'_label']=int(gain>1e-12)
            rec[rule+'_tie']=int(anytie);rec[rule+'_boundary_tie']=int(boundary)
        rec['hybrid_abs_error']=abs(rec['docid_hybrid']-rec['archived_hybrid'])
        rec['label_mismatch_original']=int(rec['docid_label']!=rec['archived_label'])
        records.append(rec)
        if i%50==0 or i==len(rows): print(f'{i}/{len(rows)}',flush=True)
    write_csv(out/'per_query_validation_and_sensitivity.csv',records)
    max_b=max(r['bm25_abs_error'] for r in records)
    max_h=max(r['hybrid_abs_error'] for r in records)
    bad_b=sum(r['bm25_abs_error']>args.tolerance for r in records)
    bad_h=sum(r['hybrid_abs_error']>args.tolerance for r in records)
    mismatch=sum(r['label_mismatch_original'] for r in records)
    verification={'n':int(len(records)),'max_bm25_ndcg_abs_error':float(max_b),'max_hybrid_ndcg_abs_error':float(max_h),
                 'bm25_mismatches':int(bad_b),'hybrid_mismatches':int(bad_h),'label_mismatches':int(mismatch),
                 'tolerance':float(args.tolerance),'strict_validation_passed':bool(bad_b==bad_h==mismatch==0)}
    (out/'validation.json').write_text(json_dumps(verification,indent=2),encoding='utf-8')
    print('Original-protocol validation:',json_dumps(verification,indent=2),flush=True)
    if not verification['strict_validation_passed']:
        print('\nSTOP: retrieval/qrels do NOT reproduce the archived source labels. The CSV is diagnostic ONLY.',flush=True)
        print('Do not interpret tie sensitivity. Check corpus/query text, preprocessing, document order, BM25 settings, model revision, and RRF.',flush=True)
        raise SystemExit(2)
    summary=[]
    origin=np.array([r['archived_label'] for r in records],dtype=int)
    oldgain=np.array([r['docid_gain'] for r in records])
    for rule in RULES:
        label=np.array([r[rule+'_label'] for r in records],dtype=int)
        gains=np.array([r[rule+'_gain'] for r in records])
        summary.append({'rule':rule,'queries':len(records),'positive':int(label.sum()),
          'negative':int((gains<-1e-12).sum()),'zero':int((abs(gains)<=1e-12).sum()),
          'changed_labels_vs_docid':int((label!=origin).sum()),
          'new_positive':int(((origin==0)&(label==1)).sum()),
          'lost_positive':int(((origin==1)&(label==0)).sum()),
          'mean_gain':float(gains.mean()),'mean_absolute_gain_change':float(np.abs(gains-oldgain).mean()),
          'hybrid_ndcg_mean':float(np.mean([r[rule+'_hybrid'] for r in records])),
          'ties_any_top5':int(sum(r[rule+'_tie'] for r in records)),
          'ties_boundary':int(sum(r[rule+'_boundary_tie'] for r in records))})
    write_csv(out/'label_sensitivity_summary.csv',summary)
    print('\nLABEL SENSITIVITY:')
    for row in summary:print(row)
    print('\nFiles:',out/'label_sensitivity_summary.csv',out/'per_query_validation_and_sensitivity.csv',out/'validation.json')
    print('Interpretation: label sensitivity ONLY. Retraining Router-11 and resetting OOF threshold are separate experiments.')

if __name__=='__main__':
    main()
