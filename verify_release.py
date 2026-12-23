import hashlib,csv,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
errors=[]
for line in (root/'CHECKSUMS_SHA256.txt').read_text().splitlines():
    sha,rel=line.split('  ',1)
    p=root/rel
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=sha:errors.append('CHECKSUM '+rel)
for name,n in [('SCIDOCS',1000),('Android',699)]:
    base=root/'analysis/bm25s_native_sparse_dense'
    d=pd.read_csv(base/(name+'_native_per_query.csv'))
    if len(d)!=n or d.query_id.astype(str).duplicated().any():errors.append('ROWS '+name)
    eff=pd.read_csv(base/'native_effectiveness_summary.csv')
    row=eff.loc[eff.dataset==name]
    if len(row)!=1:errors.append('SUMMARY ROW '+name);continue
    row=row.iloc[0]
    for field,target in [('bm25_ndcg5','bm25'),('dense_ndcg5','dense'),('hybrid_ndcg5','hybrid'),('router_ndcg5','router')]:
        x=float(d[field].mean())
        candidates=[c for c in row.index if target in c.lower() and ('ndcg' in c.lower() or 'mean' in c.lower())]
        if candidates and not any(abs(x-float(row[c]))<0.00001 for c in candidates if pd.notna(row[c])):
            errors.append('NDCG '+name+' '+field)
    for col in ('router_dense','margin_dense'):
        if not set(d[col].unique()).issubset({0,1}):errors.append('NONBINARY '+name+' '+col)
    if name=='SCIDOCS' and int(d.router_dense.sum())!=684:errors.append('K_SCIDOCS')
    if name=='Android' and int(d.router_dense.sum())!=230:errors.append('K_ANDROID')
print('Verified SHA-256 entries:',len((root/'CHECKSUMS_SHA256.txt').read_text().splitlines()))
if errors:
    print('FAIL:',errors);sys.exit(1)
print('PASS: local hashes, query counts, routing counts and available nDCG consistency checks')
