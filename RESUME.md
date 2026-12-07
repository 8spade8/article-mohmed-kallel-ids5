# Resume the research

## Current state

The source audit, revision 2 synthetic experiments, the UCI benchmark and the new `REAL_ZENODO` track have run. Evidence is in `research/audit/`, `outputs/standard/`, `outputs/external/` and `outputs/standard/zenodo/`.

**Synthetic contribution.** The nominal paired mean AP change is +0.004 with a simulator-conditioned interval from -0.008 to +0.026. Elapsed time alone reached AP 0.115, and 4 of 20 repeated shuffles equaled or exceeded the residual AP. Alert replay includes the tail of healthy episodes.

**Real data.** Zenodo 10.5281/zenodo.17491864 contains 25,475 inverter rows, including 2,733 distinct records. Each of the six incidents contains one faulty block followed by one normal block. The CSV omits timestamps and asset identifiers. On deduplicated rows the raw, residual and position-only logistic APs are 1.000, 0.998 and 0.976 for the release split, and 0.999, 0.992 and 1.000 under leave-one-incident-out. The pooled residual-minus-raw AP is −0.0321 [−0.0655, +0.0343] using a six-incident bootstrap. The regeneration corrected the sign of the prior calculation. The archive supports current-state classification. It cannot establish performance before onset.

## Next actions

- Open `delivery/START_HERE.md` for the handoff.
- Rebuild: `python scripts/run_all.py --profile standard`.
- Selected steps: `--stage zenodo`, `--stage visuals`, `--stage verify`.
- Read `docs/zenodo_data_card.md` before citing any real-data number.

## Remaining limitation

Exact reproduction of the published runs still needs the authors' preprocessing, fold assignments and incident boundaries. No real port or PLC hardware is available. Keep the independently checked public, real and synthetic evidence separate.
