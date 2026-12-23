# Query-Adaptive Retrieval — v1.1.0 reproducibility overlay (candidate)

**STATUS: PREPARED LOCALLY; NOT A PUBLISHED GITHUB RELEASE OR ZENODO DEPOSIT.**

This package is an **overlay** to the existing public project repository:
https://github.com/akazeminiari/query-adaptive-hybrid-retrieval

It contains new experimental source code, per-query evaluation data, run-level CPU measurements,
post-hoc audits, and analysis tables for the diagnostic manuscript.
The original `data/scifact/router_train_enriched.csv`, original source scripts, license and
`CITATION.cff` remain in the parent repository; clone that repository and copy this overlay
into its root before publishing a tagged snapshot.

## Main experiments and provenance

- `analysis/bm25s_native_sparse_dense/`: **BM25S-native BM25S vs Dense-only** policy, source-trained on SciFact;
  1000 SCIDOCS / 699 Android query rows, five run-level latency files, summary tables and protocol.
- `analysis/bm25s_native_hybrid/`: preceding BM25S-native **BM25S vs RRF Hybrid** experiment;
  distinguish its policies from sparse/dense experiment by the parent folder.
- `analysis/single_feature/`: eleven frozen-source one-feature routers, Dense-only nDCG,
  and 20,000-draw paired bootstrap summaries; retrospective budget matching is NOT deployable.
- `analysis/gbdt/`: source-trained gradient-boosting diagnostic baseline outputs.
- `analysis/rrf_sensitivity/`: RRF tie-breaking, source-label and transfer audits.
- `analysis/audits/`: independent per-query checks and paired bootstrap of BM25-margin.

## Reproduction of BM25S/Dense experiment (requires external BEIR datasets and encoder)

Dependencies: Python 3.13, numpy, pandas, scipy, scikit-learn, bm25s, beir,
sentence-transformers. Recorded execution package versions appear in the appropriate
`protocol.json` files; version compatibility with a clean install has not been tested.

```powershell
$env:NATIVE_ROUTER_THREADS="1"
python analysis/scripts/bm25s_native_sparse_dense_router.py --root . --runs 5 --draws 50000 --download
python analysis/scripts/audit_sparse_dense_final.py --results .\bm25s_native_sparse_dense_results
```

The study uses `data/scifact/router_train_enriched.csv` from the parent repository.
The script downloads BEIR corpora only if `--download` is specified.
Model: `sentence-transformers/all-MiniLM-L6-v2`, BM25S Lucene, SciFact-only
OOF median threshold, with NO target-trained threshold.
Run on your own machine: processor/cache, encoder download, and thread scheduling can differ.

## Audit of this bundle

Run `python verify_release.py` from this overlay directory. The verification
recomputes SHA-256 fingerprints and consistency checks on supplied summary/per-query tables.
The archive is NOT a substitute for independently rerunning BEIR retrieval and latency.

## Important missing outputs

The exact `scifact_oof.csv`, `scifact_sparse_dense_training_queries.csv`,
and `*_direct_latency_components_per_query.csv` outputs from the final native sparse/dense
run were **not provided to this package**. Likewise, complete final-run dense encoder
checkpoint revision, dependency lockfile, and low-level CPU telemetry were not provided.
Their omission must be disclosed; the published code can regenerate these on the original
input data, but this prepared overlay does not certify bitwise reproduction.

Embedding preparation values near 0.007 seconds reflect cached embedding loading,
not fresh encoding of the entire document corpus. Offline embedding/index construction
is excluded from online query latency.

No benchmark corpus or pre-trained model weights are redistributed here.

## Versioning and citation

Do not cite `v1.1.0` or a Zenodo DOI until both are actually published and verified.
Use the exact version-specific Zenodo DOI after the archive record is public.
The parent repository's LICENSE and CITATION.cff apply, subject to authors' review.
