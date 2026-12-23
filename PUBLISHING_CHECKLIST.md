# GitHub + Zenodo publication checklist

1. Review all files for privacy, licenses, sensitive metadata, and authorship.
2. Clone the repository and copy the `analysis/` directory and reproducibility README
   into the repo root. **Do not remove** the original `src/`, `data/`, `LICENSE`, `CITATION.cff`.
3. Run `python verify_release.py` in the staged files.
4. If possible, regenerate/publish missing SciFact OOF and per-query latency component files.
5. Update the project README, version metadata, and CITATION.cff to reflect v1.1.0.
6. Commit and push the reviewed changes; verify files can be fetched anonymously.
7. **Before creating a GitHub release**, sign into https://zenodo.org/account/settings/github/
   and enable this public repository for Zenodo archiving.
8. Create and publish GitHub Release tag `v1.1.0` from the commit containing all files.
9. Open https://zenodo.org/account/settings/github/ and verify the ingestion succeeded.
10. Record the public **version DOI** and record URL, then update the manuscript
    Data Availability and Code Availability text and confirm all links resolve.

Zenodo integration does not allow pre-reserving the DOI before a GitHub release;
manual Zenodo deposit is a separate route. Never invent a DOI or assume release success.

Git commands (run locally after verifying repository ownership):

    git clone https://github.com/akazeminiari/query-adaptive-hybrid-retrieval.git
    cd query-adaptive-hybrid-retrieval
    # Copy the analysis/ folder and READMEs from the prepared overlay here.
    git add analysis README_REPRODUCIBILITY_v1.1.0.md PUBLISHING_CHECKLIST.md verify_release.py CHECKSUMS_SHA256.txt
    git commit -m "Archive BM25S-native routing and diagnostic replication outputs"
    git push origin main

Then create tag/release `v1.1.0` in the GitHub Releases web interface after enabling Zenodo.
