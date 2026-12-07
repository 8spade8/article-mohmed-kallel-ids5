# Causal thermal residuals for early warning

**Question.** Does unexpected heating improve the ranking of pre-onset windows on unseen machines observed later?

**Implementation.** Fit an expected healthy temperature for each inverter sensor from ambient temperature and torque/speed histories. Subtract it from the observed temperature. Add the instantaneous residual and its trailing 12-minute mean to the raw, physical and temporal inputs of a logistic model. Compare that model with the same classifier family on raw inputs and on combined inputs without residuals. Keep time, machine codes, fault labels and simulated latent variables out of production features. The metadata-only model is an explicit negative control.

**Measured outcome.** AP was 0.087 raw, 0.089 combined and 0.091 residual. The mean raw-to-residual difference was +0.004 and the paired interval was [-0.008, +0.026]. Elapsed time alone reached mean AP 0.115. Across 20 sets of permuted training labels, mean AP across seeds had median 0.086 and a descriptive 5th–95th percentile range of 0.079–0.096. In 4 of 20 repeats, the shuffled-label baseline matched or exceeded residual AP. Combined-policy event recall was 0.050 for raw and 0.050 for residual. Replay includes healthy episode tails. A field follow-up needs dated, independent incident onset and genuinely healthy development logs.
