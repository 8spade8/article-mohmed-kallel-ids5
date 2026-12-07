# Zenodo 17491864: Eurogate Limassol telemetry

- Evidence tag: `REAL_ZENODO`
- DOI: 10.5281/zenodo.17491864
- Related article: Aslam et al., *Sensors* 25, 3923 (2025), doi 10.3390/s25133923 (`isSupplementTo`)
- Publication date: 2025-10-31, version v1, licence CC BY 4.0
- Creators: Cassera, Orphanides, Herodotou, Michaelides, Garro, Martinez Romero
- Local directory: `data/raw/zenodo_17491864/`

## Files and integrity

The record contains exactly one data file plus record metadata. There is no code, no fold assignment, no preprocessing script and no hydraulic pressure stream.

| File | Bytes | MD5 | SHA-256 |
|------|-------|-----|---------|
| `inverter_overtemperature_dataset.csv` | 1,971,058 | `cd12c322a97cabb10bc90aabb492b458` | `a4308fa4b10718218524e84b1037206f38fe89d8862fbdc90be6d4d86dbf764e` |
| `record_17491864.json` | 5,502 | — | `0803b59ea2943f53bd9b2bbc2dec62574370edd9c5abf55dc89499cafded8067` |

`src.zenodo.acquire()` checks the CSV size, MD5 and pinned SHA-256 before each run. The regeneration manifest records both local file digests.

## Schema

23 columns, 25,475 rows:

- `Incident` (1–6): the only grouping identifier.
- `EngineTemperature`; `D1`–`D4`, `H1`–`H2` inverter temperatures; `H1`–`H2`, `D1`–`D4` motor temperatures.
- `Hoist1/2SpeedReference` and `Hoist1/2TorqueReference`.
- `EngineErrorSlot1/3/5`.
- `AmbientTemperature`.
- `Failure/No Failure` (0 normal, 1 faulty).

There is no `H3InverterTemperature`, no timestamp, no straddle-carrier or machine identifier, no fault-onset column and no state code. Units are not documented in the CSV; temperatures are treated as degrees Celsius to match the article prose.

### Engine error slots

The same column mixes decimal strings and `0x`-prefixed hexadecimal strings. `src.zenodo.canonical_error()` parses `0x` values as base 16 and the rest as base 10 before one-hot encoding, so `0x1106` becomes 4,358 and `45056` stays 45,056.

## Row and label structure

| Incident | Rows | Unique records | Normal | Faulty | Fault share | Ambient (°C) | Label runs | First label |
|---------:|-----:|---------------:|-------:|-------:|------------:|-------------:|-----------:|------------:|
| 1 | 3,263 | 256 | 1,871 | 1,392 | 0.427 | 17.7 | 2 | faulty |
| 2 | 7,024 | 595 | 4,986 | 2,038 | 0.290 | 28.4 | 2 | faulty |
| 3 | 1,309 | 146 | 895 | 414 | 0.316 | 15.0 | 2 | faulty |
| 4 | 8,670 | 781 | 6,162 | 2,508 | 0.289 | 11.5 / 12.5 | 2 | faulty |
| 5 | 3,052 | 742 | 2,120 | 932 | 0.305 | 15.9 | 2 | faulty |
| 6 | 2,157 | 213 | 1,839 | 318 | 0.147 | 14.6 | 2 | faulty |

- Totals: 25,475 rows, 7,602 faulty, 17,873 normal, 2,733 exact-unique records.
- 22,742 rows (89.27%) are exact duplicates of an earlier row. Consecutive identical shares range from 0.71 to 0.91 per incident, consistent with several sensors resampled onto one shared row grid.
- Each incident has exactly two contiguous label runs, always faulty first and normal second. The release orders rows so there is no normal-to-faulty transition, which means row position is a label leak and no pre-onset horizon can be reconstructed.
- Train/test exact-feature overlap after the paper split is zero; the duplicate problem is *within* incident, not across the split.
- `AmbientTemperature` takes only seven values and is constant within an incident except incident 4 (11.5 and 12.5 °C).
- There are no missing cells and no constant feature columns.

## Paper reconciliation

The paper reports 20,210 training rows (13,860 normal / 6,350 faulty) and 5,192 test rows (3,947 / 1,245) for incidents 1–4 and 5–6. The release yields 20,266 (13,914 / 6,352) and 5,209 (3,959 / 1,250): +56 and +17 rows, with dozens of differing class counts. This is a near-reproduction of the same case study, not an exact row-level copy of Section 5.2. The 21 paper features are all present; the absent `H3InverterTemperature` confirms the Figure 6/Table 2 discrepancy noted in the forensic audit.

## Leakage rules used by this repository

1. Preprocessors, expected-temperature models and thresholds are fit on training or development partitions only.
2. Incident identity is never a feature. `position_fraction` is retained only as a diagnostic control, never as a production feature.
3. The paper split (1–4 train, 5–6 test) is reproduced for reconciliation. Because only two test incidents exist, grouped leave-one-incident-out estimates over all six incidents are also reported for every model and feature set.
4. Duplicate rows are collapsed for the primary R2 evaluation; the verbatim archive is reported as a sensitivity analysis.
5. Prospective early warning is reported as *not evaluable* on this slice. The label blocks support current-state detection only.

## What this release cannot answer

- Whether the model warns before onset: there is no pre-onset sequence and no timestamp.
- Whether performance transfers across machines: there is no machine identifier and only six incidents.
- Whether the paper's exact hyperparameters, folds or preprocessing were used: they are not released.
- Hydraulic claims: the record contains no pressure, flow or state data.

These limits are stated in the report, the data card and the verification gate. They are not failures of the download; they are properties of the released slice.
