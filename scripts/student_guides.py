"""Write the student handoff using values from the executed benchmark."""
from pathlib import Path

from delivery_content import avg, control_summary, event_summary, groups, situation, zenodo_numbers, zenodo_ready


def write(folder, name, content):
    (folder / name).write_text(content.strip() + "\n", encoding="utf-8")


def build(folder, data, profile):
    main = data["main"]
    hydro = data["audit"]["metrics"]["hydraulic"]
    t2 = groups(data, "T2", "joint")
    combined = avg(t2["logistic_combined"], "average_precision")
    _, public = situation(data)
    alert = {r[0]: r for r in event_summary(data)[1:]}
    raw_alert, residual_alert = (alert[f"logistic_{model} / combined"] for model in ("raw", "residual"))
    interval = data["intervals"].get("raw", ())
    interval_text = f"[{interval[0]:+.3f}, {interval[1]:+.3f}]" if interval else "unavailable"
    real = zenodo_numbers(data) if zenodo_ready(data) else None
    release_text = (
        f"The authors released the inverter case study on Zenodo (10.5281/zenodo.17491864, CC BY 4.0). "
        f"We verify the download by SHA-256 and audit {real['rows']:,} rows ({real['unique']:,} distinct). "
        f"On that release the random-forest accuracy is {real['rf_accuracy']:.3f} against {real['rf_accuracy_published']:.3f} published, "
        f"raw logistic AP is {real['raw_ap']:.3f}, causal residual AP is {real['residual_ap']:.3f}, and a row-position control reaches {real['position_ap']:.3f}. "
        f"The archive has no timestamps and orders each incident fault-first, so early warning is not evaluable there; the real-data result is current-state detection plus a negative finding for the residual contribution."
        if real else
        "The real-data track is not part of this build; the analysis combines a paper audit, simulations and a separate public hydraulic rig."
    )
    write(folder, "START_HERE.md", f"""
# Smart-port predictive maintenance

The project audits Aslam et al. (Sensors, 2025), independently implements hydraulic and inverter methods, and tests a causal temperature residual for inverter early warning. {release_text} The analysis therefore combines the paper audit, a verified real-data track, {profile.upper()} simulations and a separate public hydraulic rig.

The published hydraulic counts give {hydro['fault_precision']:.2%} precision and {hydro['fault_recall']:.2%} recall. In the joint machine and time holdout, the residual model had AP {main['residual']:.3f}, versus {main['raw']:.3f} for raw logistic and {combined} for combined features without residuals. The residual-minus-raw paired interval is {interval_text}. The ranking evidence is weak.

{control_summary(data)}

{public}

| Purpose | File |
|---|---|
| Submit | [Research report](research_report.pdf), [editable Word version](research_report.docx) |
| Present | [PowerPoint](presentation.pptx), [PDF](presentation.pdf), [offline slides](presentation.html), [oral script](oral_script.md) |
| Demonstrate | [Offline dashboard](dashboard/index.html), [animations](animations/), [schemas](schemas/) |
| Study | [Defense guide](defense_guide.md), [code and concepts](step_by_step_guide.md), [notebooks](notebooks/) |
| Rerun | [Reproducibility guide](reproducibility_guide.md) |
| Check evidence | [Results](results_summary.csv), [verification](verification_report.md), repository predictions |
| Review the revision | [Self-review and corrections](revision_review.md) |

Open the dashboard directly in a browser. Keep the folder structure when moving the HTML files. Run the notebooks from the complete workspace with Python dependencies installed.
""")
    write(folder, "original_contribution_summary.md", f"""
# Causal thermal residuals for early warning

**Question.** Does unexpected heating improve the ranking of pre-onset windows on unseen machines observed later?

**Implementation.** Fit an expected healthy temperature for each inverter sensor from ambient temperature and torque/speed histories. Subtract it from the observed temperature. Add the instantaneous residual and its trailing 12-minute mean to the raw, physical and temporal inputs of a logistic model. Compare that model with the same classifier family on raw inputs and on combined inputs without residuals. Keep time, machine codes, fault labels and simulated latent variables out of production features. The metadata-only model is an explicit negative control.

**Measured outcome.** AP was {main['raw']:.3f} raw, {combined} combined and {main['residual']:.3f} residual. The mean raw-to-residual difference was {main['delta']:+.3f} and the paired interval was {interval_text}. {control_summary(data)} Combined-policy event recall was {raw_alert[1]} for raw and {residual_alert[1]} for residual. Replay includes healthy episode tails. A field follow-up needs dated, independent incident onset and genuinely healthy development logs.
""")
    write(folder, "reproducibility_guide.md", """
# Reproduce the benchmark

Use Python 3.12 for the recorded environment. From the project root:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-lock.txt
.venv/Scripts/python scripts/run_all.py --profile smoke --delivery outputs/smoke/delivery
.venv/Scripts/python scripts/run_all.py --profile standard
.venv/Scripts/python scripts/run_all.py --stage test
.venv/Scripts/python scripts/run_all.py --stage verify
```

On Linux or macOS use `.venv/bin/python`. For PowerPoint and PDF rebuilding, install LibreOffice and set `PORT_RESEARCH_SOFFICE` if it is outside PATH. Deck generation uses Node and the Codex-bundled `@oai/artifact-tool`. Set `PORT_RESEARCH_ARTIFACT_TOOL` to the package path if automatic discovery fails. Use the dashboard, notebooks, or experiments independently if the deck dependency is unavailable.

The runner accepts `--seed`, `--output`, `--delivery`, `--stage` and `--force`. Use a separate output and delivery directory for new experiments. Use `--stage baseline` to run the full synthetic suite with the configured profile, including ablations and stress tests. Output directories retain predictions, split-related data, metrics, event details, logs and run settings. A rerun can reuse a matching fingerprint. Use a different output folder to verify a fresh execution.

UCI data are downloaded only when the archive is missing. The benchmark verifies the expected SHA-256 and reuses the local CC BY 4.0 archive. See the data card for provenance.

The Zenodo release (`data/raw/zenodo_17491864/`) is fetched on demand by `src.zenodo.acquire()`. Run `python -c "from pathlib import Path; from src.zenodo import acquire; print(acquire(Path('data/raw/zenodo_17491864')))"` to fetch or check the local cache. Use `Get-FileHash data/raw/zenodo_17491864/* -Algorithm SHA256` in PowerShell to verify both cached files against the data card. Run `python scripts/run_all.py --stage zenodo --profile standard --output outputs/zenodo-rerun` for a separate run with predictions and audit JSON. Use the full pipeline to build figures and deliverables. See `docs/zenodo_data_card.md` for the schema, duplicate structure and early-warning limits.
""")
    write(folder, "step_by_step_guide.md", """
# Understand and rebuild the project

1. **Read the paper.** Start with the two case studies and locate Table 1, Figure 3, Figure 5, Figure 8 and Tables 2–4. The forensic audit links each interpretation to its evidence.
2. **Check the counts.** In `src/audit_verifier.py`, `confusion_metrics` derives fault and healthy metrics from TN, FP, FN and TP. Macros average two class metrics equally. Weighted averages use support.
3. **Understand hydraulics.** In `src/simulation.py`, `hydraulic_episode` integrates pressure using pump supply, load demand and leakage. `src/hydraulic.py` extracts peak intervals and compares empirical distributions. A cumulative distribution maps a duration to a probability. A quantile maps a probability to duration. KS uses the maximum absolute CDF gap. Wasserstein measures a transport distance in the data's units.
4. **Understand heating.** Each Euler step adds heating proportional to duty and removes heat proportional to temperature above ambient. The reference fits a separate regularized linear model per inverter. `thermal_features` groups causal histories by episode. In `prospective_labels`, an onset in the next 1–20 minutes gives a positive main target, with post-onset and ambiguous end-of-episode rows excluded.
5. **Explain supervised models.** A decision tree picks rules to split a feature space. A random forest averages many randomized trees. XGBoost adds trees sequentially to reduce loss. Gaussian naive Bayes combines class-conditional feature densities under a conditional independence assumption. The shallow ANN learns an intermediate nonlinear representation. Logistic regression combines features into a linear log-odds score.
6. **Compare fairly.** `src/experiments.py` fits preprocessing and models on training data. Validation selects C, scores, calibration and thresholds. The joint test uses different machines and later times. A separate metadata-only model illustrates the risk of the episode design.
7. **Interpret errors.** `src/metrics.py` calculates row outcomes and matches alert starts with incident windows. Persistence delays alerts until multiple scores cross. Hysteresis keeps an alert active until a lower threshold. Cooldown suppresses immediate retriggers.
8. **Follow a number.** Read `outputs/standard/metrics.csv`, open its prediction file, filter valid rows and recompute AP. Read the corresponding alert rows in `events.csv` and `details.csv`. The builder reads those outputs into documents and the dashboard.
9. **Review the public benchmark.** `scripts/run_external_benchmark.py` uses ordered UCI rig cycles and an embargo around partition boundaries. It tests current pump leakage and retains held-out probabilities. Its data card explains scope.
10. **Audit the released telemetry.** `src/zenodo.py` hashes the Zenodo CSV, canonicalises mixed decimal/hex error codes, records duplicates and label runs, fits the expected-temperature references on training rows only, and writes the real-data tables. `scripts/run_zenodo_benchmark.py` runs the stage. Read `docs/zenodo_data_card.md` before interpreting any real-data metric.
11. **Rebuild and verify.** Run `python scripts/run_all.py --profile standard`. To revisit one result without retraining, open the corresponding executed notebook.
""")
    write(folder, "defense_guide.md", f"""
# Prepare for the defense

## Numbers to remember

| Evidence | Result |
|---|---|
| Published hydraulic intervals | 453 TN, 40 FP, 1 FN, 5 TP |
| Recomputed hydraulic precision and recall | {hydro['fault_precision']:.2%} and {hydro['fault_recall']:.2%} |
| Prospective AP on synthetic joint holdouts | {main['raw']:.3f} raw, {combined} combined, {main['residual']:.3f} residual, {data['null']['median']:.3f} shuffled median |
| Paired mean AP interval | {interval_text} |
| Released Zenodo rows | {f"{real['rows']:,} rows, {real['unique']:,} distinct, {real['duplicate_share']:.1%} duplicates" if real else "not built in this profile"} |
| Released-Zenodo AP | {f"raw {real['raw_ap']:.3f}, residual {real['residual_ap']:.3f}, position-only {real['position_ap']:.3f}" if real else "not built in this profile"} |
| Incident-held-out Zenodo AP | {f"raw {real['raw_loio']:.3f}, residual {real['residual_loio']:.3f}, position-only {real['position_loio']:.3f}" if real else "not built in this profile"} |
| Combined alert recall and false alerts/hour | Raw {raw_alert[1]} and {raw_alert[3]}, residual {residual_alert[1]} and {residual_alert[3]} |

## Questions and answers

**What does predictive maintenance achieve?** Detect deterioration early enough to schedule an intervention. A classifier applied after onset answers a different question.

**How did you audit the hydraulic result?** Divide 5 by 45 for precision and 5 by 6 for recall. Compare these with accuracy and the healthy-majority baseline. An absolute CDF gap is at most one, even after taking a percentile. Quantile differences in seconds can exceed 1.5.

**Why are four incidents a concern for five folds?** A disjoint validation fold with its own positive event needs at least one event. Four events cannot populate five such folds. The article omits inner fold membership, so the actual procedure is unknown.

**What did you add?** A causal expected temperature based on operating conditions, plus an instantaneous and trailing residual. The no-residual ablation holds the other input families constant.

**Did it work?** The nominal AP difference was {main['delta']:+.3f}, with interval {interval_text}. {control_summary(data)} The result is inconclusive. The low event recall also limits practical value.

**What does the released telemetry show?** {f"On the verified Zenodo release ({real['rows']:,} rows, {real['unique']:,} distinct), random-forest accuracy is {real['rf_accuracy']:.3f} against {real['rf_accuracy_published']:.3f} published, so the case study is genuine. Raw AP is {real['raw_ap']:.3f}, the causal residual is {real['residual_ap']:.3f}, and a position-only control is {real['position_ap']:.3f}. The residual-minus-raw change is {real['delta_loio']:+.3f} with interval [{real['ci_low']:+.4f}, {real['ci_high']:+.4f}]. The release orders each incident fault-first with no timestamps, so early warning is not evaluable and the residual gain is not supported there." if real else "The real-data track was not built for this profile."}

**Was a dataset published later?** Yes. Several co-authors released the inverter CSV on 31 October 2025 through Zenodo 10.5281/zenodo.17491864. The record links it to the paper. It contains six incident groups but omits machine identifiers, timestamps, training code, exact folds and the 100 ms hydraulic stream.

**How do the numbers compare with Table 4 and the simulator?** {f"Table 4 RF reports accuracy {real['rf_accuracy_published']:.4f} and recall {real['rf_recall_published']:.3f}. Our release split yields {real['rf_accuracy']:.4f} and {real['rf_recall']:.3f}." if real else "Consult the Standard run for the release comparison."} The simulator addresses a separate endpoint, the chance of an onset within the next 20 minutes. Current-state accuracy cannot validate that warning horizon.

**Why retain the simulator and UCI 447?** The simulator allows known onset, future fleet holdouts and replay of five alert policies. UCI 447 provides measured hydraulic signals on an ordered laboratory rig. These answer questions outside the released inverter slice.

**Can the simulator bias the result?** Yes. Cooling dynamics, episode duration, incidence patterns and onset observability are chosen by the project. Variation across seeds and test corruptions probes sensitivity under those choices. A field study could falsify the simulator result.

**How did you check leakage?** Test assets and times are held out jointly. Features exclude prohibited metadata and reset per episode. A causality test changes later observations and compares earlier features. The metadata control exposes the simulator's uneven risk by episode position.

**What does the public benchmark show?** {public}

**Why not deploy to the PLC?** Prepared-row inference was timed locally. Real deployment needs a verified hardware target, network and data quality measurements, incident review and shadow-mode validation.

**How can someone check your claims?** Use the prediction files, signed-off configuration, audit JSON, and verification report. Run the tests and recalculate a test metric.

**Five challenging topics to rehearse.** Exact reproduction, the CDF cutoff, independent folds, shuffled-label performance and the warning burden. For each, state the evidence, what you independently checked and the remaining uncertainty.
""")
