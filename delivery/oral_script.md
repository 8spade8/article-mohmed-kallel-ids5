# Oral presentation

Allow approximately 8–10 minutes.

## 1. Predictive maintenance at smart ports

A study of two IoT case studies and a thermal early-warning model

Open with a pump pressure alarm and an inverter cooling alarm. Ask which could give useful warning before an outage.



## 2. Hydraulic alarms and inverter faults

Aslam et al., Sensors, 2025

Point out the different sensors, sampling rates and tasks. The source paper DOI is 10.3390/s25133923.

Hydraulic case: pressure intervals and operating states on a straddle carrier. Inverter case: minute-resolution drive telemetry and supervised fault classification.

## 3. Hydraulic alarms had low precision

Published manual labels across 499 intervals

Show TP/(TP+FP) and TP/(TP+FN). A healthy-only classifier has higher accuracy because anomalies are scarce.

Precision 11.11% and recall 83.33%. Five confirmed anomalies and forty false alarms.

## 4. The published CDF rule is ambiguous

Equation and diagram checks

Explain CDF versus inverse CDF. Figure 3 and the state prose also differ. Avoid adjudicating undocumented code.

The literal CDF difference percentile is bounded by one. The stated 1.5 cutoff needs a scale or aggregation detail. Figure 3 assigns states 3 and 7 to both brakes engaged.

## 5. Eurogate released the inverter dataset

REAL_ZENODO · 31 Oct 2025 · 10.5281/zenodo.17491864

The related-identifier field links the article to this record. We hash the download and audit the schema before modelling. Say plainly what the release does not contain.

One CSV, 25,475 rows, six incidents, 21 features. Size, MD5 and SHA-256 verified before any model fit. No timestamps, machine IDs, code, folds or hydraulic stream.

## 6. Labels are ordered, not prospective

Row and label structure of the release

Point to the step in every panel. There is no normal-to-faulty transition, so a pre-onset horizon cannot be reconstructed. This is a property of the release, not a modelling choice.

89.3% of rows are exact duplicates. Each incident is one faulty block then one normal block. Row position is a leak; early warning is not evaluable.

## 7. RF accuracy is close and recall is lower

PAPER_PUBLISHED vs REAL_ZENODO · incidents 1–4 train, 5–6 test

Accuracy lands almost exactly on the published value while recall is lower. The archive is the same case study but not an exact row-level copy. Do not overclaim exact reproduction.

RF accuracy 0.953 versus 0.953 published. RF recall 0.804 versus 0.900 published. All 21 features present; H3 inverter temperature absent as audited.

## 8. Row position predicts the archived label

REAL_ZENODO · Residual ablation on deduplicated rows

The row-position result exposes the label order. The pooled incident-held-out interval reflects just six incidents. The tests do not establish a residual gain or a field warning lead time.

Raw AP 1.000; causal residual AP 0.998. Position-only control AP 0.976. Residual minus raw -0.032 [-0.0655, +0.0343].

## 9. Residuals measure unexpected heating

A causal expected-temperature model

Explain heat input versus cooling, then trace one timestamp's permitted inputs.

Estimate healthy temperature using load, ambient conditions and past observations. Subtract the estimate from the measured temperature. Summarize recent residuals and score the prospective warning window.

## 10. Validation holds out machines and time

T2 prospective inverter warning

Random rows can share neighbors and the same incident. Distinguish ranking from the alert operating point.

Fit features and models on earlier training assets. Select thresholds using a separate development partition. Score later test windows on unseen machines.

## 11. Early-warning average precision

STANDARD synthetic experiment, joint holdout

The seed-level differences range from -0.001 to +0.009. Explain the simulated fleet scope.

Raw logistic 0.087. Residual logistic 0.091. Paired mean change +0.004.

## 12. The controls limit the warning claim

Time-only and repeated shuffled-label diagnostics

Explain why episode scheduling can predict the labeled horizon. The shuffled-label distribution is descriptive.

Elapsed time alone reached AP 0.115. Shuffled-label median AP 0.086 across 20 repeats. Shuffled labels matched or exceeded the residual AP in 4 repeats.

## 13. Warning replay includes healthy episode tails

Frozen combined policy on the nominal test fleet

The AP denominator counts fully labeled windows. Replay exposure includes the additional administrative tail.

Mean event recall: raw 0.050, residual 0.050. False alerts per monitored hour: raw 0.158, residual 0.128. Monitoring ends at fault onset or administrative episode closure.

## 14. Sensor stress changes the comparison

Nominal models evaluated on perturbed test sensors

The ranking response to missing channels, noise and operating shift is useful alongside nominal scores.

Compare both models under the same corruption. Review the alert metrics before choosing an operating threshold.

## 15. Public hydraulic rig benchmark

UCI 447, ordered held-out cycles

Both models can reach ceiling ranking on a single controlled rig. Explain why this is a separate task.

On UCI 447, raw and phase/load-residual AP were 1.000 and 1.000. Balanced accuracy was 0.997 and 1.000 at the frozen 0.5 operating point. This experiment concerns current leakage in one rig.

## 16. From offline replay to a pilot

Proposed deployment

Describe shadow operation and operator feedback. Host timings quantify only the measured software path.

Validate sensor quality, units and timestamps before scoring. Measure event recall, false alerts per hour and lead time with operators. Preserve existing safety controls and verify target-device timing.

## 17. Evidence for the defense

Audit, controlled experiment and reproducibility

End by proposing the field data needed to evaluate transfer to another port.

Use the paper matrix to explain accuracy and alert burden. Trace the contribution from causal inputs to predictions. Use the report and evidence ledger to describe remaining uncertainty.
