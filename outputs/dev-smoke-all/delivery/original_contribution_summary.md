# Causal thermal residuals for early warning

**Question.** Does unexpected heating improve the ranking of pre-onset windows on unseen machines observed later?

**Implementation.** Fit an expected healthy temperature for each inverter sensor from ambient temperature and torque/speed histories. Subtract it from the observed temperature. Add the instantaneous residual and its trailing 12-minute mean to the raw, physical and temporal inputs of a logistic model. Compare that model with the same classifier family on raw inputs and on combined inputs without residuals. Keep time, machine codes, fault labels and simulated latent variables out of production features. The metadata-only model is an explicit negative control.

**Measured outcome.** AP was 0.141 raw, 0.117 combined and 0.110 residual. The mean raw-to-residual difference was -0.031 and the paired interval was [-0.108, +0.070]. Elapsed time alone reached mean AP 0.085. Across 3 sets of permuted training labels, mean AP across seeds had median 0.055 and a descriptive 5th–95th percentile range of 0.052–0.064. In 0 of 3 repeats, the shuffled-label baseline matched or exceeded residual AP. Combined-policy event recall was 0.000 for raw and 0.000 for residual. Replay includes healthy episode tails. A field follow-up needs dated, independent incident onset and genuinely healthy development logs.
