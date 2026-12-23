# Verification scope and reference release

**Reference for the corrected archive:** v1.1.2 (release pending). GitHub v1.1.1 is already published. The v1.1.2 correction updates integrity metadata and documentation; earlier tagged snapshots remain unchanged. Cite the new version-specific Zenodo DOI only after the v1.1.2 archive is published and verified.

## Verified from archived result tables

The BM25S-native sparse/dense archive contains SCIDOCS (1,000 queries) and CQADupstack–Android (699 queries) per-query results, including fixed source-only router assignments (684 and 230 dense calls, respectively), and five-run warmed online CPU latency summaries. These results permit the descriptive and matched-budget Monte Carlo comparisons stated in the manuscript to be recalculated; they do not prove that an independent execution of the full retrieval pipeline will reproduce the same outputs.

The archive also contains original BM25/Hybrid outputs and sensitivity and comparator analyses as documented in `README_REPRODUCIBILITY_v1.1.0.md`.

## Missing or incomplete provenance

- BM25S-native BM25/Hybrid per-query output is **not archived**; its summary means and latency records are available.
- Exact SciFact OOF traces and native sparse/dense query-component timings are absent.
- The relation between every archived Python script revision and the exact production run that created each CSV must be independently checked; checksum verification is only a file-integrity test.
- CPU `os.cpu_count()` reported six logical units in the supplied protocol while Ryzen 5 8400F nominally supports twelve threads; hardware-level cause was not established.
- Corrected historical ArguAna same-ID evaluations must not be presented as prespecified confirmatory evidence.

## Integrity checks

`python verify_release.py` checks repository file integrity and available numerical consistency. Keep the generated `CHECKSUMS_SHA256.txt` synchronized with the bytes **actually tracked in Git**; validate it on a fresh clone of the exact release commit. If existing hashes do not match Git-tracked scripts, do not assert success until provenance is reviewed and the checksums have been regenerated from the accepted source revisions.
