# Adversarial research review

| Area | Severity | Evidence and consequence | Correction and remaining limitation |
|---|---|---|---|
| Scientific attribution | High | Original port data require author-mediated access. An external rig or simulator could be mistaken for a reproduction. | Article reconstruction, synthetic experiments and the public rig each carry evidence labels. Exact reproduction remains unavailable. |
| Evaluation validity | High | Metadata-only AP 0.117 and shuffled-label AP 0.094 exceed residual AP 0.091. Episode timing and uncertain precursor effects can dominate apparent ranking. | Retained both controls, paired variants and jointly held-out times/assets. The evidence for early warning remains weak. |
| Mathematical correctness | High | CDF percentile is unitless and bounded by one. Applying 1.5 directly gives no alarms. | Retained a literal baseline plus quantile and KS alternatives. Authors' implementation remains unknown. |
| Uncertainty | High | Test rows overlap in time, while only five synthetic assets per seed form test clusters. | Computed a paired machine bootstrap and seed dispersion. The interval reflects simulator samples and can be unstable with five clusters. |
| Operational feasibility | High | Both combined policies recovered only 0.050 mean event recall after the exposure correction. Prepared-feature host latencies exclude I/O and feature calculation. | The corrected false alert rates are 0.158/h for raw features and 0.128/h for residuals. Field readiness still requires independent validation. |
| Software reliability | Medium | ANN reached the selected 20-epoch cap with a convergence warning in every standard seed. | Preserved warnings and hyperparameters with baseline results. No convergence claim is made. |
| Simulator validity | High | Healthy reference fitting excludes simulator-known precursor periods. In the field, healthy status is subject to detection and logging error. | Used latent metadata only to define known healthy training examples. Independent healthy labels are required for transfer. |
| Public benchmark | Medium | All raw/residual AP values reached 1.000 on a single rig with repeated interventions. | Kept the public result separate and reported the operating-point difference alongside AP. New assets and prospective events remain unevaluated. |
| Communication | Medium | Absolute change +0.004 is easy to confuse with four percentage points. | Report gives raw AP values, mean paired change, paired interval and negative controls together. |

Review performed against the repository's runs and source audit. No independent human review took place.
