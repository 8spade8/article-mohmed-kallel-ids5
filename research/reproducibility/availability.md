# Data and code availability

The published Data Availability Statement directs requests for the original port measurements to the corresponding author. The article's `isSupplementTo` relation also points to a public record, Zenodo 10.5281/zenodo.17491864, published 2025-10-31 under CC BY 4.0.

We downloaded that record and verified the single CSV (1,971,058 bytes) and its metadata. The local copy and checks are in `data/raw/zenodo_17491864/`; the SHA-256 is pinned in `src/zenodo.py`. The record contains:

- `inverter_overtemperature_dataset.csv` (23 columns, 25,475 rows, six incidents);
- the record metadata.

It does not contain source code, preprocessing scripts, cross-validation fold assignments, timestamps, machine or straddle-carrier identifiers, fault-onset columns, or the hydraulic pressure/flow stream. The public release therefore supports a near-reproduction of the inverter case study, not exact reproduction of the published runs and not prospective early warning. These limits are audited in `outputs/standard/audit/zenodo_audit.json` and documented in `docs/zenodo_data_card.md`.

The synthetic telemetry, the UCI 447 benchmark and all model code are reproducible from this repository as described in `delivery/reproducibility_guide.md`.
