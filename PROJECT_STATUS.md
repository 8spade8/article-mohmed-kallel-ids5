# Project status

| Work package | Status | Inputs, validation and expected output |
|---|---|---|
| Source and environment | VERIFIED | Original 21-page PDF and checksum. Python 3.12.10 and CPU-first pinned stack. |
| Audit and literature | VERIFIED | `python -m src.audit_verifier`. Six matrices, 24 recorded metric comparisons, equation checks, source registry and paper extraction. |
| Real-data acquisition | VERIFIED | Zenodo 10.5281/zenodo.17491864 downloaded, size/MD5/SHA-256 pinned and re-checked by `src.zenodo.acquire()`. One CSV and its record JSON. |
| Real-data audit | VERIFIED | `python scripts/run_all.py --stage zenodo`. 25,475 rows / 2,733 distinct, 89.3% duplicates, six one-transition incidents, no timestamps or machine IDs, H3 inverter temperature absent. |
| Exact original-run reproduction | PARTIAL | Release-split random-forest accuracy is 0.9530 against 0.9532 in Table 4. Fault recall is 0.804 against 0.900. The comparison uses Table 3's published selected settings and a sklearn ANN approximation. The author's folds and preprocessing remain unavailable. |
| Experimental protocol | VERIFIED | `docs/05_experimental_protocol.md`. Causal feature tests, group/time separation, validated targets and contamination diagnostics. |
| Synthetic benchmark | VERIFIED | `python scripts/run_all.py --profile standard --stage baseline`. Revision 2 replay, three seeds, elapsed-only control and 60 permutation fits. Historical results preserved in `outputs/standard-v1`. |
| Public benchmark | VERIFIED | `python scripts/run_external_benchmark.py`. UCI archive hash, ordered splits and test probabilities verified. |
| Communication | VERIFIED | Revised report, 17-slide deck, offline real-data inspector, 11 executed notebooks, 14 schemas, 8 animations and study guides. |
| Verification and delivery | SEE MANIFEST | The regeneration manifest records input hashes, executed commands, metrics and stale-claim scan results. `delivery/verification_report.md` describes the prediction, policy replay and artifact checks. |
