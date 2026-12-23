# When does query-adaptive retrieval routing outperform simple alternatives?

**Diagnostic study of cross-domain query-adaptive sparse, dense-only, and shallow-RRF hybrid retrieval**

Authors: Ali Kazemi Niari and Asma Lesani.

## Main finding

A router trained on SciFact with eleven lexical features yields limited and domain-dependent transfer performance. In BM25S-native sparse/dense evaluation, routing outperforms equal-budget random allocation on CQADupstack–Android but not on SCIDOCS. Dense-only retrieval has higher nDCG@5 than either routed policy on both targets. Mean CPU query latency decreases when dense execution is selective, but this improvement comes with quality losses and does not imply general superiority over competitive single-feature routing.

## Archive layout

- `data/scifact/`: original source training records.
- `src/`: original experimental scripts.
- `results/`: original outputs and controlled engine comparison.
- `historical_audit/`: historical ArguAna results (the original same-ID matching protocol is invalid; **not confirmatory evidence**).
- `analysis/bm25s_native_sparse_dense/`: principal post-review sparse/dense results, per-query outputs, and warmed CPU timing summaries.
- `analysis/bm25s_native_hybrid/`: earlier native hybrid experiment, **summary data only**, no per-query table.
- `analysis/single_feature/`, `analysis/gbdt/`, `analysis/rrf_sensitivity/`, `analysis/audits/`: supplementary diagnostic analyses.
- `analysis/scripts/`: archived analysis and experiment scripts.

Read [the reproducibility documentation](README_REPRODUCIBILITY_v1.1.0.md) for experiment descriptions, commands and limitations. See `VERIFICATION.md` for the scope of independent checks.

## Dataset and licensing statement

The BEIR collections and pretrained encoder are from their original sources; their original files are not redistributed here. The MIT license applies to original author-written software as described in `LICENSE`; externally sourced data and model files retain their respective terms.

## Versioned citations

Cite a **version-specific Zenodo DOI** matching the GitHub release whose data you used. The v1.1.1 release corrected metadata and script provenance relative to the frozen v1.1.0 snapshot. The v1.1.2 release corrects the final checksum and documentation and is published on GitHub. Cite the version-specific DOI of the exact archived release used; verify that the Zenodo record resolves to the matching version.
