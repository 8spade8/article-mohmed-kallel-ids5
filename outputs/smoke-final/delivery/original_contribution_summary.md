# Causal thermal residuals for early warning

**Question.** Does unexpected heating improve the ranking of pre-onset windows on unseen machines observed later?

**Implementation.** Fit an expected healthy temperature for each inverter sensor from ambient temperature and torque/speed histories. Subtract it from the observed temperature. Add the instantaneous residual and its trailing 12-minute mean to the raw, physical and temporal inputs of a logistic model. Compare that model with the same classifier family on raw inputs and on combined inputs without residuals. Keep time, machine codes, fault labels and simulated latent variables out of production features. The metadata-only model is an explicit negative control.

**Measured outcome.** AP was 0.141 raw, 0.117 combined and 0.110 residual. The mean raw-to-residual difference was -0.031 and the paired interval was [-0.108, +0.070]. The shuffled-label control reached 0.048. Combined-policy event recall was 0.000 for raw and 0.000 for residual. These runs establish a traceable test and a weak empirical result. A field follow-up needs dated, independent incident onset and genuinely healthy development logs.
