"""Shared, evidence-linked content for the report, dashboard and presentation."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

REFERENCES = [
    "Aslam et al. Machine Learning-Based Predictive Maintenance at Smart Ports Using IoT Sensor Data. Sensors 25, 3923 (2025). https://doi.org/10.3390/s25133923",
    "Kirchgässner, Wallscheid and Böcker. Thermal Neural Networks: Lumped-Parameter Thermal Modeling With State-Space Machine Learning (2021 preprint). https://arxiv.org/abs/2103.16323",
    "Roberts et al. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography (2017). https://doi.org/10.1111/ecog.02881",
    "Tatbul et al. Precision and Recall for Time Series. NeurIPS (2018). https://papers.neurips.cc/paper_files/paper/2018/hash/8f468c873a32bb0619eaeb2050ba45d1-Abstract.html",
    "Saito and Rehmsmeier. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. PLOS ONE (2015). https://doi.org/10.1371/journal.pone.0118432",
    "Helwig, Pignanelli and Schütze. Condition Monitoring of Hydraulic Systems. UCI Machine Learning Repository (2018). https://doi.org/10.24432/C5CW21",
    "Cassera et al. Straddle Carrier Telemetry data for predictive maintenance from Eurogate Limassol. Zenodo, version 1 (31 October 2025). https://doi.org/10.5281/zenodo.17491864",
]


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def evidence(output):
    rows = read_rows(output / "metrics.csv")
    event_rows = read_rows(output / "events.csv")
    paired = defaultdict(dict)
    prevalences = []
    for row in rows:
        if (row["task"], row["protocol"], row["scenario"]) == ("T2", "joint", "nominal"):
            if row["model"] in {"logistic_raw", "logistic_residual"}:
                paired[row["seed"]][row["model"]] = float(row["average_precision"])
            if row["model"] == "logistic_raw":
                prevalences.append(int(row["positive"]) / int(row["n"]))
    if not paired or any(len(models) != 2 for models in paired.values()):
        raise ValueError("The T2 nominal joint comparison requires both models for each seed.")
    seed_rows = [{"seed": key, "raw": val["logistic_raw"], "residual": val["logistic_residual"]}
                 for key, val in sorted(paired.items(), key=lambda item: int(item[0]))]
    raw = mean(row["raw"] for row in seed_rows)
    residual = mean(row["residual"] for row in seed_rows)
    differences = [row["residual"] - row["raw"] for row in seed_rows]
    headline = {"raw": raw, "residual": residual, "delta": residual - raw,
                "delta_min": min(differences), "delta_max": max(differences), "seeds": seed_rows,
                "prevalence": mean(prevalences)}
    audit = read_json(ROOT / "research/audit/computed_metrics.json")
    external = read_json(ROOT / "outputs/external/metrics.json")
    intervals = {}
    boot = defaultdict(lambda: defaultdict(dict))
    for row in read_rows(output / "uncertainty.csv"):
        boot[row["comparison"]][row["replicate"]][row["seed"]] = float(row["delta_ap"])
    for comparison, draws in boot.items():
        means = [mean(draw.values()) for draw in draws.values() if set(draw) == set(paired)]
        if means:
            low, high = np.quantile(means, [0.025, 0.975])
            intervals[comparison] = [float(low), float(high)]
    null_by_repeat = defaultdict(dict)
    for row in read_rows(output / "permutations.csv"):
        null_by_repeat[row["replicate"]][row["seed"]] = float(row["average_precision"])
    null_means = [mean(draw.values()) for draw in null_by_repeat.values() if set(draw) == set(paired)]
    null_summary = {"count": len(null_means), "means": null_means}
    if null_means:
        null_summary.update(median=float(np.median(null_means)), low=float(np.quantile(null_means, 0.05)),
                            high=float(np.quantile(null_means, 0.95)),
                            above_residual=sum(value >= residual for value in null_means))
    return {"results": rows, "events": event_rows, "main": headline, "audit": audit,
            "external": external, "edge": read_rows(output / "edge.csv"),
            "importance": read_rows(output / "importance.csv"), "intervals": intervals, "null": null_summary,
            "zenodo": read_json(output / "zenodo/summary.json"),
            "zenodo_replay": read_rows(output / "zenodo/replay.csv"),
            "zenodo_audit": read_json(output / "audit/zenodo_audit.json")}


def zenodo_ready(data):
    return bool(data.get("zenodo") and data.get("zenodo_audit"))


def zenodo_numbers(data):
    """Compact, formatted REAL_ZENODO figures shared by report, deck and dashboard."""
    summary, audit = data["zenodo"], data["zenodo_audit"]
    rf = summary["reproduction_vs_table_4"]["RF"]
    r2 = summary["r2"]["dedup"]
    loio = summary["r2_loio"]["dedup"]
    bootstrap = summary["bootstrap"]["dedup:causal_residual_minus_raw"]
    verbatim = summary["bootstrap"]["verbatim:causal_residual_minus_raw"]
    shuffle = summary["shuffle"]
    return {
        "rows": audit["rows"]["total"],
        "unique": audit["unique_rows"]["total"],
        "faulty": audit["rows"]["faulty"],
        "normal": audit["rows"]["normal"],
        "duplicate_share": audit["duplicates"]["duplicate_share"],
        "train_delta": audit["paper_counts"]["training"]["total"]["delta"],
        "test_delta": audit["paper_counts"]["test"]["total"]["delta"],
        "paper_train": audit["paper_counts"]["training"]["total"]["paper"],
        "paper_test": audit["paper_counts"]["test"]["total"]["paper"],
        "rf_accuracy": rf["accuracy"]["recomputed"],
        "rf_accuracy_published": rf["accuracy"]["published"],
        "rf_precision": rf["precision"]["recomputed"],
        "rf_recall": rf["recall"]["recomputed"],
        "rf_recall_published": rf["recall"]["published"],
        "rf_f1": rf["f1"]["recomputed"],
        "raw_ap": r2["raw"]["logistic"]["average_precision"],
        "residual_ap": r2["causal_residual"]["logistic"]["average_precision"],
        "position_ap": r2["position_only"]["logistic"]["average_precision"],
        "raw_loio": loio["raw"]["average_precision"],
        "residual_loio": loio["causal_residual"]["average_precision"],
        "position_loio": loio["position_only"]["average_precision"],
        "delta_loio": bootstrap["observed"],
        "ci_low": bootstrap["ci95"][0],
        "ci_high": bootstrap["ci95"][1],
        "delta_verbatim": verbatim["observed"],
        "verbatim_low": verbatim["ci95"][0],
        "verbatim_high": verbatim["ci95"][1],
        "shuffle_median": shuffle["median"],
        "shuffle_count": shuffle["repeats"],
        "shuffle_above": shuffle["at_or_above_observed"],
        "early_warning": summary["early_warning"]["feasible"],
        "transitions": summary["early_warning"]["normal_to_faulty_transitions"],
        "incidents": len(audit["per_incident"]),
    }


def matrix_string(metrics):
    return f"{metrics['fault_precision']:.2%} precision, {metrics['fault_recall']:.2%} recall"


def situation(data):
    h = data["main"]
    d = h["delta"]
    outcomes = ("higher" if d > 0 else "lower" if d < 0 else "equal")
    external = data["external"]
    ext = "The public benchmark was unavailable during this build."
    if external:
        raw = external["models"]["raw"]["test"]
        res = external["models"]["phase_load_residual"]["test"]
        ext = (f"On UCI 447, raw and phase/load-residual AP were "
               f"{raw['average_precision']:.3f} and {res['average_precision']:.3f}. "
               f"Balanced accuracy was {raw['balanced_accuracy']:.3f} and {res['balanced_accuracy']:.3f} "
               "at the frozen 0.5 operating point. This experiment concerns current leakage in one rig.")
    return outcomes, ext


def groups(data, task, protocol=None, scenario="nominal"):
    grouped = defaultdict(list)
    for row in data["results"]:
        if row["task"] == task and (protocol is None or row["protocol"] == protocol) and row["scenario"] == scenario:
            grouped[row["model"]].append(row)
    return grouped


def avg(rows, key):
    values = [float(row[key]) for row in rows if row.get(key) not in {"", None, "nan"}]
    return f"{mean(values):.3f}" if values else "—"


def event_summary(data):
    selected = [r for r in data["events"] if r["task"] == "T2" and r["protocol"] == "joint"
                and r["scenario"] == "nominal" and r["model"] in {"logistic_raw", "logistic_residual"}]
    names = sorted({(r["model"], r["policy"]) for r in selected})
    table = [["Model / policy", "Recall", "Precision", "False/h", "Lead (min)"]]
    for model, policy in names:
        rows = [r for r in selected if (r["model"], r["policy"]) == (model, policy)]
        table.append([f"{model} / {policy}", *[avg(rows, key) for key in
                     ("event_recall", "event_precision", "false_alerts_per_hour", "median_lead_minutes")]])
    return table


def control_summary(data):
    t2 = groups(data, "T2", "joint")
    elapsed = avg(t2["logistic_elapsed_only"], "average_precision")
    null = data["null"]
    return (f"Elapsed time alone reached mean AP {elapsed}. Across {null['count']} sets of permuted training labels, "
            f"mean AP across seeds had median {null['median']:.3f} and a descriptive 5th–95th percentile range "
            f"of {null['low']:.3f}–{null['high']:.3f}. In {null['above_residual']} of {null['count']} repeats, "
            "the shuffled-label baseline matched or exceeded residual AP.")


def combined_policy_summary(data):
    table = {row[0]: row for row in event_summary(data)[1:]}
    return table["logistic_raw / combined"], table["logistic_residual / combined"]


def report(data, profile):
    main = data["main"]
    audit = data["audit"]["metrics"]
    hydro = audit["hydraulic"]
    outcome, external = situation(data)
    real = zenodo_numbers(data) if zenodo_ready(data) else None
    seed_ids = ", ".join(row["seed"] for row in main["seeds"])
    t2 = groups(data, "T2", "joint")
    controls = (f"The initial single permuted-training-label control reached AP {avg(t2['permuted_train_labels'], 'average_precision')}. "
                f"The diagnostic metadata-only control reached {avg(t2['logistic_metadata'], 'average_precision')}. "
                + control_summary(data) +
                " Time and episode structure can predict the location of labeled windows inside this simulator.")
    baseline_event, residual_event = combined_policy_summary(data)
    if real:
        access = (f"The authors released the inverter case study on Zenodo (10.5281/zenodo.17491864): {real['rows']:,} rows "
                  f"from six incidents, of which {real['unique']:,} are distinct. We verify the download by SHA-256 and "
                  "audit it against the published protocol before modelling. The release contains no code, fold assignment, "
                  "timestamp, machine identifier or hydraulic stream, so exact reproduction of the published runs and "
                  "prospective early warning both remain unevaluable.")
    else:
        access = ("The real-data track is not part of this build; the synthetic and UCI tracks are reported below.")
    paragraphs = [
        ("Abstract", [
            f"Aslam et al. used industrial IoT records to detect hydraulic anomalies and classify inverter faults at smart ports [1]. "
            f"We audited their published arithmetic, independently implemented documented methods on simulated telemetry, and evaluated a causal expected-temperature residual for prospective inverter warning. "
            f"Across seeds {seed_ids} in the {profile.upper()} profile, jointly held-out machines and times yielded mean average precision (AP) of {main['raw']:.3f} for raw logistic features and {main['residual']:.3f} for residual features. "
            f"The mean paired change was {main['delta']:+.3f}, with seed differences from {main['delta_min']:+.3f} to {main['delta_max']:+.3f}. "
            f"An elapsed-time-only control reached AP {avg(t2['logistic_elapsed_only'], 'average_precision')}, giving weak evidence for a transferable warning signal. "
            f"The hydraulic paper matrix gives {matrix_string(hydro)} on 499 labeled intervals. " + access,
            "Keywords. Industrial IoT, predictive maintenance, empirical CDF, thermal residuals, time-series validation."
        ]),
        ("1. Article and maintenance problem", [
            "Aslam et al. studied hydraulic pressure cycling and drive temperatures in port handling equipment [1]. "
            "Hydraulic charging raises accumulator pressure. Fluid demand and internal leakage lower pressure, so an alarm should account for vehicle state and pressure-cycle phase. "
            "An inverter's switching and conduction losses raise temperature while heat exchange removes energy at a rate that depends on cooling and ambient temperature.",
            "Their architecture connects equipment sensors, PLC data, edge ingestion and analytics [1, Fig. 1]. "
            "The hydraulic study groups state-matched pressure intervals and compares pressure distributions with reference data. "
            "The inverter study applies an ANN, decision tree, random forest, XGBoost and Gaussian naive Bayes to labeled minute records.",
            "Two questions have different labels. Current-state detection assigns a label to the present observation. Early warning tests whether a fault starts in a future horizon and values warnings that arrive before a maintenance decision deadline."
        ]),
        ("2. Forensic and mathematical audit", [
            f"Table 1 records TN=453, FP=40, FN=1 and TP=5. Accuracy is {hydro['accuracy']:.2%}, specificity is {hydro['specificity']:.2%}, and a majority rule yields {hydro['majority_accuracy']:.2%} accuracy. "
            "High majority-rule accuracy is expected with six positives among 499 intervals. Precision measures the fraction of alarms confirmed by manual labels. Recall measures the fraction of labeled anomalies found.",
            "A CDF evaluates F(x)=P(X≤x). The generalized quantile Q(p)=inf{x:F(x)≥p} maps a probability to a pressure. "
            "The literal percentile of absolute CDF differences is bounded by one. A cutoff of 1.5 requires a different interpretation, such as pressure-cycle quantile differences in seconds, or an undocumented scale. "
            "The published table retains five true positives. The executed synthetic literal rule and alternative rules use distinct names.",
            "The binary weights shown in Figure 3 are 4 for spreader, 2 for parking brake and 1 for service brake. States 1 and 5 imply service on and parking off. Both brakes on map to 3 and 7. "
            "Figure 5 places the selected point near FPR 0.46 by visual reading. Table 1 gives 40/493 ≈ 0.081 at a matching sensitivity. Cohort or aggregation details could reconcile the two.",
            f"Figure 8 gives ANN fault-class F1 {audit['ANN']['fault_f1']:.5f}. All displayed Table 4 accuracies match the matrices to four decimal places. "
            "Macro P/R/F1 is closest among audited conventions, although 14 of 15 entries exceed ordinary rounding differences at three decimals. "
            "Different aggregation across incidents or folds could explain the gaps. The published metrics and recomputed values appear in the audit ledger.",
            "For one training scenario the article describes four fault events and five-fold grid search. Five disjoint, fault-event-positive folds cannot come from four such groups. "
            "The paper does not give fold membership. Row-level overlap, equipment identity and post-onset signals remain methodological risks rather than observed leakage."
        ]),
        ("3. Related work and access investigation", [
            "Temporal and hierarchical dependence motivate blocked validation [3]. Unseen-machine and later-time partitions ask a stricter question than random row evaluation. "
            "Rare positive labels motivate precision–recall summaries with an explicit prevalence reference [5]. "
            "Event-aware precision and recall give credit to meaningful overlap in time [4]. Our episode policy instead uses an explicit pre-onset horizon and one credited match per incident.",
            "Low-order thermal networks offer a physically interpretable way to estimate temperature under varying load [2]. "
            "Our residual features build on that idea through causal estimates and window summaries. The assignment contribution is an implemented and controlled evaluation for this paper's two maintenance settings.",
            "The publisher lists data access upon request [1]. The article's related-identifier metadata also links to Zenodo 10.5281/zenodo.17491864, which we downloaded, checked by SHA-256 and audited. "
            "That release contains the inverter case study only: one CSV plus record metadata, with no pressure stream, no code and no fold assignments. "
            "The public UCI rig from Helwig et al. [6] provides an independently sourced hydraulic comparison."
        ]),
        ("4. Simulator and feature engineering", [
            "Hydraulic simulation advances pressure with a discrete supply-minus-demand-minus-leak balance at a tenth of a second. "
            "Operating-state changes vary fluid demand, while hysteretic pump commands create charge and decay cycles. "
            "Fault mechanisms include internal leakage, weak pumping and intermittent demand. Scored intervals use observed pressure and state.",
            "The inverter simulator advances coupled motor and inverter temperatures once per minute. Heating increases with load and cooling depends on excess temperature above ambient. "
            "Asset parameters, duty cycles, stochastic sensor error, missingness and progressive cooling loss vary the observed trajectories. "
            "Simulated onset, severity and latent faults are reserved for labels or evaluation.",
            "The contribution estimates healthy expected temperature from available history and load context, then computes residual r(t)=Tobserved(t)−Texpected(t). "
            "Causal summaries of residual persistence complement a raw-feature logistic model. A perturbation after time t must leave the score features at and before t invariant.",
            "Simulator coefficients are phenomenological. Physics-informed feature gains can reflect a match to simulator assumptions, and cooling mechanisms that lack a measurable precursor limit achievable warning."
        ]),
        ("5. Experimental protocol", [
            f"The {profile.upper()} benchmark uses independent simulation seeds {seed_ids}. The T1 incident-cohort experiment emulates current-state classification using simulated cohorts and a held-out incident test set. "
            "The T2 primary experiment uses a joint split in which the final observations come from different machines and later times than development.",
            "Final thresholds come from development data. Preprocessing and fitted healthy references depend on training data. "
            "Report average precision as the primary ranking metric. The metric weights precision by increments in recall. Prevalence is the expected AP reference for an uninformative ranking.",
            "The point analysis requires complete forecast windows. For incident replay, monitoring begins after warmup and continues until onset or episode closure, including the healthy episode tail. "
            "Unmatched alerts count against alert precision within this administrative replay. "
            "Report event recall, event precision, false warning episodes per monitored hour and the lead time among matched incidents. "
            "Thresholding, persistence and cooldown are operating choices. Positive event lead time cannot be inferred from row accuracy.",
            "Raw and residual logistic variants share labels, test rows and evaluation rules. Alternate feature sets, hydraulic baselines, corrupted observations and diagnostic splits provide controls. "
            "Machine resampling within each seed describes uncertainty conditional on this simulation design. Shared rows and overlapping windows are unsuitable as independent bootstrap units. "
            "The revision added the elapsed-only and repeated label-shuffle diagnostics after inspecting the first run. "
            "Training labels are shuffled, regularization uses the original validation labels, and the test windows stay fixed. The percentiles are descriptive."
        ]),
        *([("6. Released Eurogate Limassol telemetry (REAL_ZENODO)", [
            f"The article's related-identifier metadata resolves to Zenodo 10.5281/zenodo.17491864, a CC BY 4.0 release dated 2025-10-31. "
            f"We downloaded the single CSV (1,971,058 bytes) and its record JSON, verified the Zenodo MD5 and a SHA-256 digest, and froze the files. "
            f"The archive has 23 columns and {real['rows']:,} rows across six incidents: {real['normal']:,} normal and {real['faulty']:,} faulty. "
            "All 21 features named in Table 2 are present. H3InverterTemperature is absent, which confirms the Figure 6 discrepancy found in the forensic audit.",
            f"Only {real['unique']:,} rows ({real['unique'] / real['rows']:.1%}) are distinct; {real['duplicate_share']:.1%} are exact duplicates, arriving in consecutive runs consistent with several sensors resampled onto one shared grid. "
            "Rows are therefore not independent observations. Each incident contains exactly one faulty block followed by one normal block, always in that order. "
            "There is no timestamp, no machine identifier and no normal-to-faulty transition. Row position predicts the label, and a prospective pre-onset horizon cannot be reconstructed. "
            "The release supports current-state detection only; early warning is not evaluable on this slice.",
            f"The paper reports {real['paper_train']:,} training and {real['paper_test']:,} test rows for incidents 1-4 and 5-6. The release yields {real['train_delta']:+d} and {real['test_delta']:+d} rows respectively, with class counts that differ by a few dozen. "
            f"That is a near-reproduction of the same case study, not a row-level copy of Section 5.2. Recomputing the random-forest row of Table 4 on the release gives accuracy {real['rf_accuracy']:.4f} against {real['rf_accuracy_published']:.4f} published, "
            f"precision {real['rf_precision']:.3f}, recall {real['rf_recall']:.3f} against {real['rf_recall_published']:.3f}, and F1 {real['rf_f1']:.3f}. "
            "Zenodo explicitly links this release to the article. The recall gap shows that the operating point differs. "
            "R1 uses the published Table 3 selected settings with a sklearn ANN approximation. It does not repeat the full tuning grid. "
            "Row-stratified CV is an interpolation diagnostic. Leave-one-incident-out evaluates six complete incident holdouts. "
            "The regimes have different held-out populations, so the score gap combines split and case-mix effects.",
            f"With duplicates collapsed, raw logistic AP is {real['raw_ap']:.3f}, the causal expected-temperature residual reaches {real['residual_ap']:.3f}, and a position-only control reaches {real['position_ap']:.3f} on the paper split. "
            f"Under leave-one-incident-out evaluation the three values are {real['raw_loio']:.3f}, {real['residual_loio']:.3f} and {real['position_loio']:.3f}. "
            f"Pooled held-out scores give residual minus raw AP of {real['delta_loio']:+.3f} with a six-incident cluster-bootstrap interval of [{real['ci_low']:+.4f}, {real['ci_high']:+.4f}]. "
            f"The verbatim sensitivity analysis gives {real['delta_verbatim']:+.3f} [{real['verbatim_low']:+.4f}, {real['verbatim_high']:+.4f}]. "
            f"The shuffled-classifier-label null has median AP {real['shuffle_median']:.3f} across {real['shuffle_count']} repeats for the residual arm. "
            f"{real['shuffle_above']} repeats match or exceed the observed residual AP. The healthy temperature reference remains fixed for this control.",
            "R2 excludes engine error slots from its production candidates. An error-slot-only model tests their association with the labels. "
            "TreeSHAP and permutation attribution describe the R1 feature set and the release's distribution. "
            "The stress test corrupts held-out sensor values before feature construction and freezes both the healthy reference and classifiers. "
            "The incident folds and six-cluster interval provide limited evidence for generalization. The study found no robust residual advantage for current-state detection.",
        ])] if real else []),
        ("7. Synthetic results", [
            f"On the synthetic joint holdout, residual logistic AP was {outcome} by {abs(main['delta']):.3f} on average. "
            f"Raw AP was {main['raw']:.3f} and residual AP was {main['residual']:.3f}. "
            f"Mean positive prevalence was {main['prevalence']:.3f}. The robustness exhibit applies frozen nominal models to perturbed test observations.",
            controls,
            f"The combined alert policy recalled {baseline_event[1]} of baseline and {residual_event[1]} of residual-model events on average. "
            f"It generated {baseline_event[3]} and {residual_event[3]} false alerts per observed hour, respectively. "
            "Low recall limits the operational usefulness of this operating point.",
            "Hydraulic rules illustrate different operating points. The CDF-bound audit explains why the literal fixed cutoff can fail. "
            "The empirical-quantile and state-conditioned distribution variants make the intended comparison mathematically explicit.",
            external
        ]),
        ("8. Industrial deployment assessment", [
            "A candidate edge system would receive timestamped PLC/OPC UA measurements and retain per-asset causal state. "
            "Schema, unit, staleness and availability checks would gate feature updates. An alert should carry asset, sensor status, score, threshold and episode time. "
            "Operators would use it to triage inspections alongside existing safety interlocks.",
            "Validate model and threshold versions on replay, then in shadow mode. Review false alerts and confirmed incidents with maintenance personnel. "
            "Deploy with a fallback rule or abstention when critical sensors fail and monitor operating-regime shifts. Record model updates and rollback decisions.",
            "The edge benchmark measures local host software where available. Feature acquisition, network jitter, PLC timing, hardware reliability and operator response require target-site tests."
        ]),
        ("9. Limitations and conclusion", [
            "On the released Zenodo slice the label blocks are ordered faulty-then-normal, so no pre-onset horizon exists. "
            "A row-position-only diagnostic ranks fault labels almost perfectly. The real-data tests provide no robust positive AP gain from replacing absolute temperatures with residual features. "
            "The synthetic controls likewise give only weak evidence for early-warning performance. "
            "Validation data informed both sigmoid calibration and policy thresholds, and healthy reference training uses the simulator's precursor labels.",
            "The exact published runs remain unverified without the authors' preprocessing, incident boundaries and fold assignments. "
            "The release is a single case study with six incidents, two of which form the published test set. "
            "A field follow-up should freeze an asset-level split, define independent incident onset and expose alert costs across unseen periods before comparing maintenance interventions.",
            "The source-linked audit, verified download and traceable predictions make it possible to reproduce the calculations and defend the limits of the contribution. "
            "The measured warning trade-off belongs to the documented scenario, sampling rate and test cohorts."
        ]),
        ("References", [f"[{index}] {item}" for index, item in enumerate(REFERENCES, 1)]),
    ]
    return paragraphs


def deck(data, profile):
    main = data["main"]
    hydro = data["audit"]["metrics"]["hydraulic"]
    _, external = situation(data)
    raw_alert, residual_alert = combined_policy_summary(data)
    control = data["null"]
    real = zenodo_numbers(data) if zenodo_ready(data) else None
    if real:
        release = [
            {"title": "Eurogate released the inverter dataset", "subtitle": "REAL_ZENODO · 31 Oct 2025 · 10.5281/zenodo.17491864",
             "body": [f"One CSV, {real['rows']:,} rows, six incidents, 21 features.",
                      "Size, MD5 and SHA-256 verified before any model fit.",
                      "No timestamps, machine IDs, code, folds or hydraulic stream."],
             "notes": "The related-identifier field links the article to this record. We hash the download and audit the schema before modelling. Say plainly what the release does not contain."},
            {"title": "Labels are ordered, not prospective", "subtitle": "Row and label structure of the release",
             "figure": "12_zenodo_label_order.png",
             "body": [f"{real['duplicate_share']:.1%} of rows are exact duplicates.",
                      "Each incident is one faulty block then one normal block.",
                      "Row position is a leak; early warning is not evaluable."],
             "notes": "Point to the step in every panel. There is no normal-to-faulty transition, so a pre-onset horizon cannot be reconstructed. This is a property of the release, not a modelling choice."},
            {"title": "RF accuracy is close and recall is lower", "subtitle": "PAPER_PUBLISHED vs REAL_ZENODO · incidents 1–4 train, 5–6 test",
             "figure": "13_zenodo_reproduction.png",
             "body": [f"RF accuracy {real['rf_accuracy']:.3f} versus {real['rf_accuracy_published']:.3f} published.",
                      f"RF recall {real['rf_recall']:.3f} versus {real['rf_recall_published']:.3f} published.",
                      "All 21 features present; H3 inverter temperature absent as audited."],
             "notes": "Accuracy lands almost exactly on the published value while recall is lower. The archive is the same case study but not an exact row-level copy. Do not overclaim exact reproduction."},
            {"title": "Row position predicts the archived label", "subtitle": "REAL_ZENODO · Residual ablation on deduplicated rows",
             "figure": "15_zenodo_ablation.png",
             "body": [f"Raw AP {real['raw_ap']:.3f}; causal residual AP {real['residual_ap']:.3f}.",
                      f"Position-only control AP {real['position_ap']:.3f}.",
                      f"Residual minus raw {real['delta_loio']:+.3f} [{real['ci_low']:+.4f}, {real['ci_high']:+.4f}]."],
             "notes": "The row-position result exposes the label order. The pooled incident-held-out interval reflects just six incidents. The tests do not establish a residual gain or a field warning lead time."},
        ]
    else:
        release = [
            {"title": "Data access note", "subtitle": "Scope of this build",
             "body": ["The released Eurogate Limassol archive is not part of this build.",
                      "The analysis combines a paper audit, simulations and an independent UCI rig."],
             "notes": "Distinguish the authors' measurements, recomputed figures and this project's experimental sources."},
        ]
    return [
        {"title": "Predictive maintenance at smart ports", "subtitle": "A study of two IoT case studies and a thermal early-warning model",
         "body": [], "notes": "Open with a pump pressure alarm and an inverter cooling alarm. Ask which could give useful warning before an outage."},
        {"title": "Hydraulic alarms and inverter faults", "subtitle": "Aslam et al., Sensors, 2025",
         "body": ["Hydraulic case: pressure intervals and operating states on a straddle carrier.",
                  "Inverter case: minute-resolution drive telemetry and supervised fault classification."],
         "notes": "Point out the different sensors, sampling rates and tasks. The source paper DOI is 10.3390/s25133923."},
        {"title": "Hydraulic alarms had low precision", "subtitle": "Published manual labels across 499 intervals",
         "body": [f"Precision {hydro['fault_precision']:.2%} and recall {hydro['fault_recall']:.2%}.",
                  "Five confirmed anomalies and forty false alarms."], "figure": "01_paper_confusion.png",
         "notes": "Show TP/(TP+FP) and TP/(TP+FN). A healthy-only classifier has higher accuracy because anomalies are scarce."},
        {"title": "The published CDF rule is ambiguous", "subtitle": "Equation and diagram checks",
         "body": ["The literal CDF difference percentile is bounded by one.",
                  "The stated 1.5 cutoff needs a scale or aggregation detail.",
                  "Figure 3 assigns states 3 and 7 to both brakes engaged."],
         "notes": "Explain CDF versus inverse CDF. Figure 3 and the state prose also differ. Avoid adjudicating undocumented code."},
        *release,
        {"title": "Residuals measure unexpected heating", "subtitle": "A causal expected-temperature model",
         "body": ["Estimate healthy temperature using load, ambient conditions and past observations.",
                  "Subtract the estimate from the measured temperature.",
                  "Summarize recent residuals and score the prospective warning window."],
         "notes": "Explain heat input versus cooling, then trace one timestamp's permitted inputs."},
        {"title": "Validation holds out machines and time", "subtitle": "T2 prospective inverter warning",
         "body": ["Fit features and models on earlier training assets.",
                  "Select thresholds using a separate development partition.",
                  "Score later test windows on unseen machines."],
         "notes": "Random rows can share neighbors and the same incident. Distinguish ranking from the alert operating point."},
        {"title": "Early-warning average precision", "subtitle": f"{profile.upper()} synthetic experiment, joint holdout",
         "body": [f"Raw logistic {main['raw']:.3f}.",
                  f"Residual logistic {main['residual']:.3f}.",
                  f"Paired mean change {main['delta']:+.3f}."],
         "chart": [main["raw"], main["residual"]],
         "notes": f"The seed-level differences range from {main['delta_min']:+.3f} to {main['delta_max']:+.3f}. Explain the simulated fleet scope."},
        {"title": "The controls limit the warning claim", "subtitle": "Time-only and repeated shuffled-label diagnostics",
         "figure": "10_label_shuffle_control.png",
         "body": [f"Elapsed time alone reached AP {avg(groups(data, 'T2', 'joint')['logistic_elapsed_only'], 'average_precision')}.",
                  f"Shuffled-label median AP {control['median']:.3f} across {control['count']} repeats.",
                  f"Shuffled labels matched or exceeded the residual AP in {control['above_residual']} repeats."],
         "notes": "Explain why episode scheduling can predict the labeled horizon. The shuffled-label distribution is descriptive."},
        {"title": "Warning replay includes healthy episode tails", "subtitle": "Frozen combined policy on the nominal test fleet",
         "body": [f"Mean event recall: raw {raw_alert[1]}, residual {residual_alert[1]}.",
                  f"False alerts per monitored hour: raw {raw_alert[3]}, residual {residual_alert[3]}.",
                  "Monitoring ends at fault onset or administrative episode closure."],
         "notes": "The AP denominator counts fully labeled windows. Replay exposure includes the additional administrative tail."},
        {"title": "Sensor stress changes the comparison", "subtitle": "Nominal models evaluated on perturbed test sensors",
         "figure": "03_robustness.png", "body": ["Compare both models under the same corruption.",
                  "Review the alert metrics before choosing an operating threshold."],
         "notes": "The ranking response to missing channels, noise and operating shift is useful alongside nominal scores."},
        {"title": "Public hydraulic rig benchmark", "subtitle": "UCI 447, ordered held-out cycles",
         "body": [external], "notes": "Both models can reach ceiling ranking on a single controlled rig. Explain why this is a separate task."},
        {"title": "From offline replay to a pilot", "subtitle": "Proposed deployment",
         "body": ["Validate sensor quality, units and timestamps before scoring.",
                  "Measure event recall, false alerts per hour and lead time with operators.",
                  "Preserve existing safety controls and verify target-device timing."],
         "notes": "Describe shadow operation and operator feedback. Host timings quantify only the measured software path."},
        {"title": "Evidence for the defense", "subtitle": "Audit, controlled experiment and reproducibility",
         "body": ["Use the paper matrix to explain accuracy and alert burden.",
                  "Trace the contribution from causal inputs to predictions.",
                  "Use the report and evidence ledger to describe remaining uncertainty."],
         "notes": "End by proposing the field data needed to evaluate transfer to another port."},
    ]
