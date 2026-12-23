# Query-adaptive retrieval: reproducibility materials (v1.1.2)

This repository contains source-domain SciFact training records, original query-level retrieval outputs, and post-review analyses of query-adaptive sparse, dense-only, and shallow-RRF hybrid retrieval. Its versioned GitHub Releases and corresponding Zenodo archives provide immutable snapshots.

## Scope of the v1.1.2 correction release

- `analysis/bm25s_native_sparse_dense/`: BM25S-native, SciFact-trained BM25S/Dense-only routing; SCIDOCS and Android query-level effectiveness, five-run warmed latency summaries, and recorded protocol.
- `analysis/bm25s_native_hybrid/`: BM25S-native BM25S/Hybrid study; **summary effectiveness, run-level latency, and protocol only**. The original per-query results of this experiment are **not present** in the archived package; do not claim to reproduce its per-query metrics from these files.
- `analysis/single_feature/`: Dense-only and source-trained one-feature baselines; retrospective budget matching and paired bootstrap comparisons.
- `analysis/gbdt/`: exploratory nonlinear baseline outputs.
- `analysis/rrf_sensitivity/`: RRF tie, label, and domain-transfer sensitivity analyses.
- `analysis/audits/`: matched-budget comparison of the BM25S/Dense Router and BM25-margin and checks on effectiveness/latency summaries.
- `analysis/scripts/`: analysis and experiment scripts; see the provenance note below.

These are experimental records and reproduction aids, **not a claim of independent end-to-end reproduction** of all original experiments. The BEIR corpora and encoder weights are obtained from their original providers, not redistributed here.

## Main experimental protocol

The principal post-review experiment compares BM25S-only and dense-only retrieval using a query router trained on **SciFact alone** (647 queries). It uses eleven lexical features, labels derived from whether dense-only nDCG@5 exceeds BM25S-only nDCG@5, and a source-only out-of-fold median threshold. SCIDOCS and CQADupstack–Android are held-out evaluation collections. Source-trained margin-only routing and matched-budget random allocation are baselines. The CPU timing runs use warmed models and exclude indexing and corpus embedding creation. `embedding_prepare_s` near 0.007 s in the sparse/dense protocol measures loading cached embeddings, not fresh document encoding.

## Reproduction and checks

Example on Windows PowerShell, with suitable dependencies and original BEIR datasets:

```powershell
$env:NATIVE_ROUTER_THREADS = "1"
python analysis/scripts/bm25s_native_sparse_dense_router.py --root . --runs 5 --draws 50000 --download
python analysis/scripts/audit_sparse_dense_final.py --results .\bm25s_native_sparse_dense_results
python verify_release.py
```

The archived scripts are supplied for research use. **Matching SHA-256 checksums establishes file integrity, not that a specific script revision generated an existing CSV.** Authors should separately validate script-to-output provenance against their run records before asserting full executable reproducibility.

## Known limitations

- The BM25S-native **BM25/Hybrid** folder does not contain its per-query output, so only archived summary-level evidence is available for that experiment.
- Exact SciFact OOF and per-query latency component traces from the final BM25S/Dense run are not included in this archive.
- Full corpus embedding encoding, CPU model/cache details and deterministic end-to-end reproduction have not been independently verified across environments.
- Retrospective top-K matching is an exploratory analysis, not a deployable source-only routing threshold.

## Citation

The **v1.1.2** GitHub release is published: https://github.com/akazeminiari/query-adaptive-hybrid-retrieval/releases/tag/v1.1.2 . It corrects the integrity checksum and documentation without changing the reported numerical results. The reported Zenodo DOI is https://doi.org/10.5281/zenodo.25561509 ; verify its record and matching version before relying on that DOI for citation. See `CITATION.cff`. Earlier tagged releases remain unchanged.
