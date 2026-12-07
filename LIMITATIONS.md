# Limitations

- The published Data Availability Statement points to the corresponding author, but the related-identifier metadata also exposes Zenodo 10.5281/zenodo.17491864. We downloaded and verified that release. It contains only the inverter case study: one CSV and record metadata, with no source code, no fold assignments, no timestamps, no machine identifiers and no hydraulic stream. Exact reproduction of the published runs is therefore still blocked.
- The release has 25,475 rows but only 2,733 distinct records (89.3% exact duplicates), arriving in consecutive runs. Rows are not independent observations. The primary real-data evaluation collapses duplicates; the verbatim archive is reported as a sensitivity check.
- Each of the six incidents is one contiguous faulty block followed by one contiguous normal block, always in that order. There is no normal-to-faulty transition. Prospective early warning cannot be reconstructed from this slice, and the paper split has only two test incidents.
- On the release, the raw, causal-residual and position-only logistic models all rank near ceiling. The row-position control is a label leak, so physical-feature gains cannot be separated from ordering. The position control is reported as a diagnostic, never as a deployment feature.
- The reported random-forest accuracy matches Table 4 (0.9530 vs 0.9532) but recall does not (0.804 vs 0.900). The release is the same case study, not a row-level copy of Section 5.2.
- A simulated fleet cannot establish external validity for a physical port.
- A public rig with ordered fault-state labels supports cycle-level detection. Field prognostics requires dated incident records and independent equipment cohorts.
- Host inference timings do not characterize PLC scan time or industrial edge hardware.
- The synthetic metadata-only and permuted-label controls reached higher mean AP than the nominal residual model. The joint comparison gives weak evidence for prospective forecasting.
- The paired synthetic bootstrap represents five held-out machines per simulator seed. It cannot quantify uncertainty for industrial transfer. The six-incident real-data cluster bootstrap is descriptive.
- The healthy temperature fit for the synthetic fleet uses simulator-known healthy development segments; the real-data fit uses healthy rows from training incidents only. Comparable healthy periods would need independent evidence on real assets.
- T1 uses approximate ANN details and substitutes three fit cohorts plus one threshold cohort for the article's four development incidents.
- The core experiments include blocked evaluation, ablation, sensor stress and exact TreeSHAP. Expanded temporal architectures, exhaustive optimization, a hardware pilot and extended-profile execution are outside the verified package.
