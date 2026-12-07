# Decision log

- Preserve the original filename and binary. Source SHA-256 is `DF43C915DB2F3E585B2D99CD2D8D617C6F2038A8446C33E18B9A8452023D430C`.
- Keep exact reproduction, real-data, synthetic experiments and external-data benchmarks distinct. Use a public hydraulic rig to check transfer of evaluation ideas under its own task definition.
- Use the CPU first. Source protocol details and frozen experiment settings live alongside implementation.
- Use the article's `isSupplementTo` relation to Zenodo 10.5281/zenodo.17491864 as the real-data source. Pin the file size, record MD5 and SHA-256. Refuse to run on a changed file. The record holds one CSV plus metadata; treat the absence of code, folds, timestamps and identifiers as properties of the release, not as an acquisition failure.
- Parse `EngineErrorSlot1/3/5` with a single canonical integer decoder because the archive mixes `0x`-prefixed and decimal strings within the same slot.
- Make the deduplicated archive the primary R2 evaluation and the verbatim archive a sensitivity check. Report the paper split (incidents 1-4 / 5-6) for reconciliation and leave-one-incident-out for grouped uncertainty. Refit the expected-temperature reference inside every LOIO fold, so no held-out incident contributes healthy rows to its own residual features.
- Report the position-fraction control as a diagnostic, never as a deployment feature. Report prospective early warning as not evaluable on this release.
- Keep the negative real-data result in the ledger, report, deck and guides. Do not substitute synthetic evidence for it.
