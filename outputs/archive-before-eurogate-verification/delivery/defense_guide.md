# Prepare for the defense

## Numbers to remember

| Evidence | Result |
|---|---|
| Published hydraulic intervals | 453 TN, 40 FP, 1 FN, 5 TP |
| Recomputed hydraulic precision and recall | 11.11% and 83.33% |
| Prospective AP on synthetic joint holdouts | 0.087 raw, 0.089 combined, 0.091 residual, 0.086 shuffled median |
| Paired mean AP interval | [-0.008, +0.026] |
| Released Zenodo rows | 25,475 rows, 2,733 distinct, 89.3% duplicates |
| Released-Zenodo AP | raw 1.000, residual 1.000, position-only 0.976 |
| Combined alert recall and false alerts/hour | Raw 0.050 and 0.158, residual 0.050 and 0.128 |

## Questions and answers

**What does predictive maintenance achieve?** Detect deterioration early enough to schedule an intervention. A classifier applied after onset answers a different question.

**How did you audit the hydraulic result?** Divide 5 by 45 for precision and 5 by 6 for recall. Compare these with accuracy and the healthy-majority baseline. An absolute CDF gap is at most one, even after taking a percentile. Quantile differences in seconds can exceed 1.5.

**Why are four incidents a concern for five folds?** A disjoint validation fold with its own positive event needs at least one event. Four events cannot populate five such folds. The article omits inner fold membership, so the actual procedure is unknown.

**What did you add?** A causal expected temperature based on operating conditions, plus an instantaneous and trailing residual. The no-residual ablation holds the other input families constant.

**Did it work?** The nominal AP difference was +0.004, with interval [-0.008, +0.026]. Elapsed time alone reached mean AP 0.115. Across 20 sets of permuted training labels, mean AP across seeds had median 0.086 and a descriptive 5th–95th percentile range of 0.079–0.096. In 4 of 20 repeats, the shuffled-label baseline matched or exceeded residual AP. The result is inconclusive. The low event recall also limits practical value.

**What does the released telemetry show?** On the verified Zenodo release (25,475 rows, 2,733 distinct), random-forest accuracy is 0.953 against 0.953 published, so the case study is genuine. Raw AP is 1.000, the causal residual is 1.000, and a position-only control is 0.976. The residual-minus-raw change is +0.006 with interval [-0.0002, +0.0875]. The release orders each incident fault-first with no timestamps, so early warning is not evaluable and the residual gain is not supported there.

**Can the simulator bias the result?** Yes. Cooling dynamics, episode duration, incidence patterns and onset observability are chosen by the project. Variation across seeds and test corruptions probes sensitivity under those choices. A field study could falsify the simulator result.

**How did you check leakage?** Test assets and times are held out jointly. Features exclude prohibited metadata and reset per episode. A causality test changes later observations and compares earlier features. The metadata control exposes the simulator's uneven risk by episode position.

**What does the public benchmark show?** On UCI 447, raw and phase/load-residual AP were 1.000 and 1.000. Balanced accuracy was 0.997 and 1.000 at the frozen 0.5 operating point. This experiment concerns current leakage in one rig.

**Why not deploy to the PLC?** Prepared-row inference was timed locally. Real deployment needs a verified hardware target, network and data quality measurements, incident review and shadow-mode validation.

**How can someone check your claims?** Use the prediction files, signed-off configuration, audit JSON, and verification report. Run the tests and recalculate a test metric.

**Five challenging topics to rehearse.** Exact reproduction, the CDF cutoff, independent folds, shuffled-label performance and the warning burden. For each, state the evidence, what you independently checked and the remaining uncertainty.
