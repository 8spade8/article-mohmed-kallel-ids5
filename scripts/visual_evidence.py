"""Rebuild scientific figures, system schemas, and illustrative animations."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from matplotlib.animation import FuncAnimation, PillowWriter
from PIL import Image, ImageDraw, ImageFont
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

NAVY = "#10283f"
TEAL = "#007d74"
BLUE = "#4275a4"
ORANGE = "#b35b25"


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.labelcolor": NAVY,
                         "text.color": NAVY, "axes.edgecolor": "#a6b6bf",
                         "xtick.color": NAVY, "ytick.color": NAVY})


def save(fig, folder, name):
    for extension in ("png", "svg"):
        fig.savefig(folder / f"{name}.{extension}", dpi=300 if "zenodo" in name else 165,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)


def footnote(fig, text):
    fig.set_layout_engine("constrained", rect=(0, 0.07, 1, 0.93))
    fig.text(0.01, 0.018, text, fontsize=9)


def supplemental_figures(folder, output, data):
    rows = pd.DataFrame(data["results"])
    seed = data["main"]["seeds"][0]["seed"]
    subset = rows.loc[(rows.seed == seed) & rows.scenario.eq("nominal")]
    raw = pd.read_csv(output / f"hydraulic_example_{seed}.csv.gz")
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, layout="constrained")
    t = raw.timestamp / 60
    axes[0].plot(t, raw.PM2, lw=0.9, color=TEAL)
    axes[0].set(ylabel="PM2 (bar)", title=f"Hydraulic sensor sample, synthetic seed {seed}")
    for channel in ("PM7", "PM25", "PM33"):
        axes[1].plot(t, raw[channel], lw=0.8, label=channel)
    axes[1].set(ylabel="Pressure (bar)")
    axes[1].legend(frameon=False, ncols=3)
    axes[2].step(t, raw.state, where="post", color=BLUE)
    axes[2].set(ylabel="State code", xlabel="Elapsed minutes")
    save(fig, folder, "05_hydraulic_telemetry")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    reference = pd.read_csv(output / f"hydraulic_references_{seed}.csv")
    for state, group in reference.groupby("state"):
        values = np.sort(group.seconds)
        axes[0].step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=f"State {state}")
    axes[0].set(xlabel="Completed cycle (s)", ylabel="ECDF", title="Healthy training references")
    axes[0].legend(frameon=False)
    for model in ("ks_pooled", "ks_state", "quantile90"):
        match = subset.loc[subset.task.eq("H1") & subset.model.eq(model)].iloc[0]
        scored = pd.read_csv(output / match.prediction_file).query("valid")
        p, r, _ = precision_recall_curve(scored.y_true, scored.score)
        axes[1].plot(r, p, label=model.replace("_", " "))
    axes[1].set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.03), title="Hydraulic test ranking")
    axes[1].legend(frameon=False)
    fig.suptitle(f"Synthetic H1, seed {seed}")
    save(fig, folder, "06_hydraulic_distributions")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), layout="constrained")
    for model, color in (("logistic_raw", BLUE), ("logistic_residual", TEAL)):
        match = subset.loc[subset.task.eq("T2") & subset.protocol.eq("joint") & subset.model.eq(model)].iloc[0]
        scored = pd.read_csv(output / match.prediction_file)
        p, r, _ = precision_recall_curve(scored.y_true, scored.score)
        fpr, tpr, _ = roc_curve(scored.y_true, scored.score)
        observed, predicted = calibration_curve(scored.y_true, scored.score, n_bins=6, strategy="quantile")
        label = model.replace("logistic_", "")
        axes[0].plot(r, p, color=color, label=label)
        axes[1].plot(fpr, tpr, color=color)
        axes[2].plot(predicted, observed, "o-", color=color)
    axes[0].axhline(scored.y_true.mean(), color=ORANGE, ls="--", label="Prevalence")
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
    axes[0].legend(frameon=False)
    axes[1].plot([0, 1], [0, 1], ":", color="gray")
    axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    max_cal = max(0.16, max(axes[2].get_ylim()[1], axes[2].get_xlim()[1]))
    axes[2].plot([0, max_cal], [0, max_cal], ":", color="gray")
    axes[2].set(xlabel="Mean uncalibrated score", ylabel="Observed fraction", title="Reliability by score quantile")
    fig.suptitle(f"Synthetic T2 joint test, seed {seed}")
    save(fig, folder, "07_inverter_test_diagnostics")

    coefficients = pd.DataFrame(data["importance"])
    example = coefficients.loc[coefficients.seed.eq(seed) & coefficients.model.eq("residual")].copy()
    example["coefficient"] = example.coefficient.astype(float)
    chosen = example.reindex(example.coefficient.abs().nlargest(10).index).sort_values("coefficient")
    names = (chosen.feature.str.replace("continuous__", "", regex=False)
             .str.replace("InverterTemperature", " inverter", regex=False)
             .str.replace("MotorTemperature", " motor", regex=False).str.replace("_", " "))
    fig, ax = plt.subplots(figsize=(9.5, 5.4), layout="constrained")
    ax.barh(names, chosen.coefficient, color=np.where(chosen.coefficient >= 0, TEAL, ORANGE))
    ax.axvline(0, color=NAVY, linewidth=0.8)
    ax.set(xlabel="Fitted log-odds coefficient", title=f"Residual model coefficient magnitudes, seed {seed}")
    footnote(fig, "SYNTHETIC  |  Standardized continuous predictors  |  Correlated inputs can redistribute coefficients")
    save(fig, folder, "08_feature_coefficients")

    thermal_replay(folder, output, seed)
    controls = data["null"]["means"]
    fig, ax = plt.subplots(figsize=(8.0, 4.5), layout="constrained")
    ax.hist(controls, bins=max(3, min(9, len(controls) // 2)), color=BLUE, alpha=0.78,
            label="Shuffled training labels")
    ax.axvline(data["main"]["residual"], color=TEAL, linewidth=2.5, label="Residual model")
    ax.axvline(data["main"]["prevalence"], color=ORANGE, linestyle="--", label="Mean prevalence")
    ax.set(xlabel="Mean average precision across seeds", ylabel="Repeat count",
           title="Early-warning AP against shuffled-label controls")
    ax.legend(frameon=False)
    footnote(fig, "SYNTHETIC  |  Label-shuffle diagnostic on reused joint holdouts")
    save(fig, folder, "10_label_shuffle_control")
    metadata = [
        ("01_paper_confusion", "Hydraulic confusion matrix", "Aslam et al. Table 1", "PAPER_RECOMPUTED", "research/audit/computed_metrics.json", "interval counts"),
        ("02_paired_average_precision", "Paired prospective AP", "T2 joint", "SYNTHETIC_CONTRIBUTION", "metrics.csv", "probability"),
        ("03_robustness", "Test-time sensor stress", "T2 joint", "SYNTHETIC_CONTRIBUTION", "metrics.csv", "AP"),
        ("04_hydraulic_alarm_tradeoff", "Hydraulic precision and recall", "H1 episode", "SYNTHETIC_BASELINE", "metrics.csv", "rates"),
        ("05_hydraulic_telemetry", "Hydraulic sensor sample", f"H1 seed {seed}", "SYNTHETIC_BASELINE", f"hydraulic_example_{seed}.csv.gz", "minutes, bar"),
        ("06_hydraulic_distributions", "Hydraulic distributions and PR", f"H1 seed {seed}", "SYNTHETIC_BASELINE", f"hydraulic_references_{seed}.csv and predictions", "seconds, probability"),
        ("07_inverter_test_diagnostics", "Inverter PR, ROC and reliability", f"T2 joint seed {seed}", "SYNTHETIC_CONTRIBUTION", "predictions", "rates"),
        ("08_feature_coefficients", "Standardized coefficient diagnostics", f"T2 joint seed {seed}", "SYNTHETIC_CONTRIBUTION", "importance.csv", "log-odds weight"),
        ("09_thermal_replay", "Thermal replay and local contributions", f"T2 joint seed {seed}", "SYNTHETIC_CONTRIBUTION",
         f"telemetry_t2_{seed}.csv.gz and predictions", "degrees Celsius, minutes, log-odds"),
        ("10_label_shuffle_control", "Early-warning AP against shuffled-label controls", "T2 joint",
         "SYNTHETIC_BASELINE", "permutations.csv and metrics.csv", "AP and replicate count"),
    ]
    config = json.loads((output / "summary.json").read_text(encoding="utf-8"))["configuration_sha256"]
    entries = [{"identifier": ident, "title": title, "dataset_and_experiment": exp, "evidence": category,
                "source": source, "units": units, "configuration_sha256": None if i == 0 else config,
                "caption": title, "creation_script": "scripts/visual_evidence.py",
                "location": "Technical figures" if i > 3 else "Report audit and results"}
               for i, (ident, title, exp, category, source, units) in enumerate(metadata)]
    entries.extend(zenodo_figures(folder, output))
    (folder / "figure_manifest.json").write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")


def zenodo_figures(folder, output):
    """Real-data track figures. Returns manifest entries, empty when the stage is absent."""
    summary_path = output / "zenodo/summary.json"
    audit_path = output / "audit/zenodo_audit.json"
    if not summary_path.is_file() or not audit_path.is_file():
        return []
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    config = summary.get("configuration_sha256")
    made = []
    plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 13,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11})

    per = pd.DataFrame(audit["per_incident"]).sort_values("incident")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    x = np.arange(len(per))
    axes[0].bar(x - 0.2, per.rows, 0.4, color=BLUE, label="Rows")
    axes[0].bar(x + 0.2, per.unique_rows, 0.4, color=TEAL, label="Unique records")
    axes[0].set(xticks=x, xticklabels=[f"Incident {i}" for i in per.incident], ylabel="Records",
                title="Released rows versus distinct records")
    axes[0].legend(frameon=False)
    axes[1].bar(x, per.prevalence, 0.55, color=ORANGE)
    axes[1].set(xticks=x, xticklabels=[f"Incident {i}" for i in per.incident], ylim=(0, 1),
                ylabel="Fault-window share", title="Label prevalence by incident")
    footnote(fig, "REAL_ZENODO  |  Zenodo 10.5281/zenodo.17491864  |  Exact duplicates collapsed for the right panel")
    save(fig, folder, "11_zenodo_inventory")
    made.append(("11_zenodo_inventory", "Released rows, unique records and prevalence", "REAL_ZENODO",
                 "audit/zenodo_audit.json"))

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 5.4), layout="constrained", sharex=False)
    frame = pd.read_csv(Path(audit["provenance"]["local_path"]), usecols=["Incident", "Failure/No Failure"])
    for ax, incident in zip(axes.ravel(), sorted(frame.Incident.unique())):
        group = frame.loc[frame.Incident.eq(incident), "Failure/No Failure"].to_numpy()
        ax.step(np.arange(len(group)), group, where="post", color=TEAL, lw=1.2)
        ax.set(ylim=(-0.15, 1.15), yticks=[0, 1], yticklabels=["Normal", "Fault"],
               title=f"Incident {incident}: {len(group):,} rows")
        ax.set_xlabel("Row position")
    fig.suptitle("Every incident is one contiguous fault block followed by one normal block")
    footnote(fig, "REAL_ZENODO  |  Row order is a label leak: no normal-to-fault transition exists")
    save(fig, folder, "12_zenodo_label_order")
    made.append(("12_zenodo_label_order", "Label runs by row order", "REAL_ZENODO",
                 "data/raw/zenodo_17491864/inverter_overtemperature_dataset.csv"))

    reproduction = summary["reproduction_vs_table_4"]
    displays = list(reproduction)
    metrics = ["accuracy", "precision", "recall", "f1"]
    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    width = 0.2
    positions = np.arange(len(displays))
    for offset, metric in enumerate(metrics):
        published = [reproduction[name][metric]["published"] for name in displays]
        recomputed = [reproduction[name][metric]["recomputed"] for name in displays]
        ax.plot(positions + (offset - 1.5) * width, published, "o", color=BLUE, ms=5)
        ax.plot(positions + (offset - 1.5) * width, recomputed, "x", color=ORANGE, ms=7)
    ax.plot([], [], "o", color=BLUE, ms=5, label="Published")
    ax.plot([], [], "x", color=ORANGE, ms=7, label="Recomputed")
    ax.set(xticks=positions, xticklabels=displays, ylim=(0.7, 1.02),
           title="Table 4 published values versus recomputation on the release")
    ax.legend(frameon=False, ncols=2, loc="lower left")
    footnote(fig, "REAL_ZENODO  |  Paper split incidents 1-4 train, 5-6 test  |  Circles published, crosses recomputed")
    save(fig, folder, "13_zenodo_reproduction")
    made.append(("13_zenodo_reproduction", "Table 4 reproduction on released rows", "REAL_ZENODO and PAPER_PUBLISHED",
                 "zenodo/summary.json"))

    table = summary["r1"]["dedup_paper_split"]
    naive = summary["r1"]["dedup_naive_5fold"]
    grouped = summary["r1"]["dedup_loio_grouped"]
    names = list(table)
    labels = [table[name].get("average_precision") for name in names]
    row = [naive[name]["average_precision"] for name in names]
    group = [grouped[name]["average_precision"] for name in names]
    fig, ax = plt.subplots(figsize=(10.5, 5.2), layout="constrained")
    positions = np.arange(len(names))
    ax.bar(positions - 0.25, labels, 0.25, color=BLUE, label="Paper split (incidents 1-4 / 5-6)")
    ax.bar(positions, row, 0.25, color=TEAL, label="Naive row 5-fold CV")
    ax.bar(positions + 0.25, group, 0.25, color=ORANGE, label="Grouped leave-one-incident-out")
    ax.set(xticks=positions, xticklabels=names, ylim=(0, 1.03), ylabel="Average precision",
           title="Ranking quality depends on what is held out")
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    footnote(fig, "REAL_ZENODO  |  Deduplicated archive  |  AP is threshold-independent")
    save(fig, folder, "14_zenodo_regimes")
    made.append(("14_zenodo_regimes", "Model AP by validation regime", "REAL_ZENODO", "zenodo/r1_models.csv"))

    split = summary["r2"]["dedup"]
    loio = summary["r2_loio"]["dedup"]
    order = ["raw", "combined_no_residual", "causal_residual", "residual_plus_raw",
             "inverter_temperature_only", "error_flags_only", "position_only",
             "position_ambient", "ambient_only"]
    order = [name for name in order if name in split]
    paper = [split[name]["logistic"]["average_precision"] for name in order]
    grouped_values = [loio[name]["average_precision"] for name in order]
    fig, ax = plt.subplots(figsize=(11.6, 4.8), layout="constrained")
    positions = np.arange(len(order))
    ax.bar(positions - 0.2, paper, 0.4, color=BLUE, label="Paper split")
    ax.bar(positions + 0.2, grouped_values, 0.4, color=TEAL, label="Leave-one-incident-out")
    ax.set(xticks=positions, xticklabels=[name.replace("_", " ") for name in order],
           ylim=(0, 1.03), ylabel="Average precision", title="Residual ablation and confounding controls (logistic)")
    ax.tick_params(axis="x", labelrotation=24, labelsize=8)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    footnote(fig, "REAL_ZENODO  |  Row-position-only is a control, not a deployable feature  |  Deduplicated archive")
    save(fig, folder, "15_zenodo_ablation")
    made.append(("15_zenodo_ablation", "Residual ablation and position control", "REAL_ZENODO",
                 "zenodo/r2_ablation.csv"))

    replay = pd.read_csv(output / "zenodo/replay.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, layout="constrained")
    axes[0].plot(replay.position, replay.observed, color=BLUE, lw=1.0, label="Observed H1 inverter")
    axes[0].plot(replay.position, replay.expected, color=TEAL, lw=1.0, label="Healthy expected")
    onset = int(replay.loc[replay.label.eq(0), "position"].min()) if replay.label.eq(0).any() else None
    if onset is not None:
        axes[0].axvline(onset, color=ORANGE, ls=":", label="Fault/normal boundary")
    axes[0].set(ylabel="Temperature (°C)", title="Incident 5: observed versus causal expected temperature")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].plot(replay.position, replay.score, color=ORANGE, lw=1.0)
    axes[1].set(xlabel="Row position within incident", ylabel="Score", title="Residual-model score along the archived order")
    footnote(fig, "REAL_ZENODO  |  Expected temperature fitted on healthy incident-1-4 rows only  |  Incident 5, deduplicated")
    save(fig, folder, "16_zenodo_replay")
    made.append(("16_zenodo_replay", "Observed and expected temperature replay", "REAL_ZENODO", "zenodo/replay.csv"))

    importance = pd.read_csv(output / "zenodo/importance.csv")
    importance = importance.loc[importance.method.eq("TreeSHAP")].head(12).sort_values("importance")
    fig, ax = plt.subplots(figsize=(9.6, 5.0), layout="constrained")
    ax.barh(importance.feature.str.replace("numeric__", "", regex=False).str.replace("flags__", "", regex=False),
            importance.importance, color=TEAL)
    ax.set(xlabel="Mean absolute TreeSHAP contribution", title="XGBoost feature attribution on the release")
    footnote(fig, "REAL_ZENODO  |  Paper Fig. 6 highlights H3 inverter temperature, absent from the release")
    save(fig, folder, "17_zenodo_importance")
    made.append(("17_zenodo_importance", "TreeSHAP attribution", "REAL_ZENODO", "zenodo/importance.csv"))

    metrics = ("accuracy", "f1", "recall", "precision")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, metric in zip(axes.flat, metrics, strict=True):
        ax.plot(displays, [reproduction[name][metric]["published"] for name in displays],
                "o-", color=BLUE, label="Paper Table 4")
        for key, color, label in (
            ("verbatim_paper_split", TEAL, "Release incident split"),
            ("verbatim_naive_5fold", "#6d5c99", "Row CV on train"),
            ("verbatim_loio_grouped", ORANGE, "Incident CV"),
        ):
            result = summary["r1"][key]
            keys = ("ann", "decision_tree", "random_forest", "xgboost", "gaussian_nb")
            by_display = dict(zip(("ANN", "DT", "RF", "XGBoost", "GNB"), keys, strict=True))
            ax.plot(displays, [result[by_display[name]][metric] for name in displays],
                    "o-", color=color, label=label)
        ax.set(title=metric.capitalize(), ylim=(0, 1.03))
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    footnote(fig, "PAPER_PUBLISHED and REAL_ZENODO  |  Table 4 P/R/F1 averaging differs or is unresolved")
    save(fig, folder, "fig_zenodo_audit_comparison")
    made.append(("fig_zenodo_audit_comparison", "Paper Table 4 and release validation regimes",
                 "PAPER_PUBLISHED and REAL_ZENODO", "zenodo/summary.json"))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    comparators = {"raw": "Raw", "combined_no_residual": "Combined", "causal_residual": "Residual",
                   "position_only": "Row position", "ambient_only": "Ambient"}
    for key, label in comparators.items():
        path = output / "zenodo/predictions" / f"r2_dedup_paper_split_{key}_logistic_outer.csv.gz"
        rows = pd.read_csv(path)
        precision, recall, _ = precision_recall_curve(rows.y_true, rows.score)
        axes[0].step(recall, precision, where="post", label=label)
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Held-out PR curves")
    axes[0].legend(frameon=False, fontsize=8)
    pos = np.arange(len(comparators))
    for offset, metric in ((-0.18, "average_precision"), (0.18, "f1")):
        axes[1].barh(pos + offset, [split[key]["logistic"][metric] for key in comparators],
                     height=0.34, label="AP" if offset < 0 else "F1")
    axes[1].set(yticks=pos, yticklabels=list(comparators.values()), xlim=(0, 1.03), title="AP and F1")
    axes[1].legend(frameon=False)
    shuffles = pd.read_csv(output / "zenodo/shuffle.csv")
    for key in ("raw", "causal_residual"):
        values = shuffles.loc[shuffles.feature_set.eq(key), "average_precision"]
        axes[2].hist(values, bins=np.linspace(0, 1, 11), alpha=.55, label=comparators[key])
    axes[2].axvline(split["causal_residual"]["logistic"]["average_precision"], color=ORANGE,
                    linestyle="--", label="Observed residual")
    axes[2].set(xlim=(0, 1.03), xlabel="Average precision", ylabel="Replicates", title="Shuffled-label controls")
    axes[2].legend(frameon=False, fontsize=8)
    footnote(fig, "REAL_ZENODO  |  Deduplicated paper split  |  Logistic regression")
    save(fig, folder, "fig_zenodo_residual_ablation")
    made.append(("fig_zenodo_residual_ablation", "Held-out PR curves, paired metrics and shuffle controls",
                 "REAL_ZENODO", "zenodo/r2_ablation.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    axes[0].barh(importance.feature.str.split("__", n=1).str[-1], importance.importance, color=TEAL)
    axes[0].set(title="Exact TreeSHAP", xlabel="Mean absolute contribution")
    permutation = pd.read_csv(output / "zenodo/importance.csv").query("method == 'Permutation AP decrease'")
    permutation = permutation.head(12).sort_values("importance")
    axes[1].barh(permutation.feature, permutation.importance, xerr=permutation["std"], color=BLUE)
    axes[1].set(title="Permutation importance", xlabel="Held-out AP decrease (mean ± SD)")
    footnote(fig, "REAL_ZENODO  |  XGBoost  |  H3 inverter temperature in paper Fig. 6 is absent from this CSV")
    save(fig, folder, "fig_zenodo_shap_comparison")
    made.append(("fig_zenodo_shap_comparison", "TreeSHAP and permutation attribution with Figure 6 reconciliation",
                 "REAL_ZENODO", "zenodo/importance.csv"))

    stress = pd.read_csv(output / "zenodo/stress.csv")
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for name, color in (("raw", BLUE), ("causal_residual", TEAL)):
        rows = stress.loc[stress.feature_set.eq(name)]
        ax.plot(rows.scenario.str.replace("_", " "), rows.average_precision,
                "o-", color=color, label=comparators[name])
    ax.set(ylim=(0, 1.04), ylabel="Average precision", title="Held-out sensor corruptions with frozen models")
    ax.tick_params(axis="x", labelrotation=20)
    ax.legend(frameon=False)
    footnote(fig, "REAL_ZENODO  |  Corruptions applied to sensor values before feature generation")
    save(fig, folder, "fig_zenodo_stress_tests")
    made.append(("fig_zenodo_stress_tests", "Frozen-model sensor stress tests",
                 "REAL_ZENODO", "zenodo/stress.csv"))

    entries = []
    for identifier, title, category, source in made:
        entries.append({"identifier": identifier, "title": title, "dataset_and_experiment": "Eurogate Limassol release",
                        "evidence": category, "source": source, "units": "see caption",
                        "configuration_sha256": config, "caption": title,
                        "creation_script": "scripts/visual_evidence.py", "location": "Real-data track"})
    return entries


def thermal_replay(folder, output, seed):
    from threadpoolctl import threadpool_limits
    from src.experiments import fit_thermal
    from src.features import fit_healthy_reference, prospective_labels, select_feature_sets, thermal_features
    from src.simulation import INVERTERS

    recorded = json.loads((output / "summary.json").read_text(encoding="utf-8"))["evaluation"]["thermal"]
    frame = pd.read_csv(output / f"telemetry_t2_{seed}.csv.gz", low_memory=False)
    train, val, test = [frame.partition.eq(key) for key in ("train", "validation", "test")]
    window, horizon = recorded["rolling_minutes"], recorded["horizon_minutes"]
    labels, eligible = prospective_labels(frame, horizon, recorded["warmup_minutes"])
    parts = thermal_features(frame, window)
    reference = fit_healthy_reference(frame, parts[-1], parts[0], train)
    features = select_feature_sets(frame, parts, reference, window)["residual"]
    positive = frame.loc[test & eligible & labels.eq(1)].iloc[0]
    trace = frame.loc[frame.episode_id.eq(positive.episode_id)]
    route = trace.index[trace.timestamp.eq(positive.timestamp)]
    with threadpool_limits(limits=1):
        model = fit_thermal(features, labels, train & eligible, val & eligible, int(seed), recorded["candidate_c"])
    table = pd.read_csv(output / f"predictions/T2_joint_nominal_logistic_residual_{seed}.csv.gz")
    probability = table.loc[table.row_id.eq(positive.row_id), "score"].iloc[0]
    design = model[0].transform(features.loc[route])[0]
    assert np.isclose(model.predict_proba(features.loc[route])[0, 1], probability, atol=1e-8)
    attribution = pd.Series(design * model[-1].coef_[0], index=model[0].get_feature_names_out())
    largest = attribution.abs().nlargest(6).index
    components = attribution.loc[largest].sort_values()
    sensor = INVERTERS[0]
    expected = reference[sensor].predict(parts[-1].loc[trace.index])
    relative = trace.timestamp - positive.fault_onset
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.12, 1]})
    ax.axvspan(-horizon, 0, color="#d9f3eb", label="Warning window")
    ax.plot(relative, trace[sensor], color=BLUE, label="Observed")
    ax.plot(relative, expected, color=TEAL, label="Expected")
    ax.axvline(0, color=ORANGE, linestyle=":")
    ax.set(xlabel="Minutes from simulated onset", ylabel="Temperature (°C)", title="First eligible test incident")
    ax.legend(frameon=False)
    labels = (components.index.str.replace("continuous__", "", regex=False)
              .str.replace("Temperature", " temp", regex=False).str.replace("_", " "))
    bars.barh(labels, components, color=np.where(components >= 0, TEAL, ORANGE))
    bars.axvline(0, color=NAVY, linewidth=0.8)
    bars.set(xlabel="Contribution to log-odds", title=f"First positive window, score {probability:.3f}")
    footnote(fig, f"SYNTHETIC  |  Seed {seed}  |  Displayed terms are the six largest absolute contributions")
    save(fig, folder, "09_thermal_replay")


def figures(folder, rows, main, audit_matrix):
    folder.mkdir(parents=True, exist_ok=True)
    style()
    fig, ax = plt.subplots(figsize=(7.6, 4.5), layout="constrained")
    ax.imshow(np.log1p(audit_matrix), cmap="Blues", vmin=0)
    for (i, j), value in np.ndenumerate(audit_matrix):
        ax.text(j, i, str(value), ha="center", va="center", fontsize=20,
                color="white" if value > 100 else NAVY)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Healthy", "Anomalous"],
           yticklabels=["Healthy", "Anomalous"], xlabel="Predicted interval label",
           ylabel="Manual interval label", title="Hydraulic confusion matrix")
    footnote(fig, "PAPER_RECOMPUTED  |  Aslam et al., Table 1 (n = 499)")
    save(fig, folder, "01_paper_confusion")

    fig, ax = plt.subplots(figsize=(8.3, 4.4), layout="constrained")
    for item in main["seeds"]:
        ax.plot([0, 1], [item["raw"], item["residual"]], "o-", color=BLUE, alpha=0.6)
    ax.plot([0, 1], [main["raw"], main["residual"]], "s-", color=TEAL,
            linewidth=3, label="Mean across seeds")
    ax.axhline(main["prevalence"], ls="--", color=ORANGE, label="Mean positive prevalence")
    ymax = max(0.12, 1.17 * max(max(r["raw"], r["residual"]) for r in main["seeds"]))
    ax.set(xticks=[0, 1], xticklabels=["Raw logistic", "Residual logistic"],
           xlim=(-0.3, 1.3), ylim=(0, ymax), ylabel="Average precision",
           title="Early-warning ranking on held-out machines and later times")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower right", frameon=False)
    footnote(fig, "SYNTHETIC_BASELINE and SYNTHETIC_CONTRIBUTION  |  T2, joint split")
    save(fig, folder, "02_paired_average_precision")

    selected = [r for r in rows if r["task"] == "T2" and r["protocol"] == "joint"
                and r["model"] in {"logistic_raw", "logistic_residual"}]
    scenarios = list(dict.fromkeys(r["scenario"] for r in selected))
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    highest = 0.0
    for offset, model, label, color in [
        (-0.18, "logistic_raw", "Raw logistic", BLUE),
        (0.18, "logistic_residual", "Residual logistic", TEAL),
    ]:
        means = []
        for scenario in scenarios:
            values = [float(r["average_precision"]) for r in selected
                      if r["scenario"] == scenario and r["model"] == model and r["average_precision"]]
            means.append(np.mean(values) if values else np.nan)
        highest = max(highest, *[v for v in means if np.isfinite(v)])
        ax.bar(np.arange(len(scenarios)) + offset, means, 0.36, label=label, color=color)
    ax.set(xticks=np.arange(len(scenarios)), xticklabels=[s.replace("_", " ") for s in scenarios],
           ylim=(0, max(0.12, highest * 1.25)), ylabel="Mean average precision", title="Sensor and operating stress tests")
    ax.tick_params(axis="x", labelrotation=18, labelsize=9)
    ax.legend(frameon=False)
    footnote(fig, "SYNTHETIC  |  T2, joint holdout  |  Mean across available seeds per scenario")
    save(fig, folder, "03_robustness")

    selected = [r for r in rows if r["task"] == "H1" and r["scenario"] == "nominal"]
    group = [(key, [r for r in selected if r["model"] == key])
             for key in dict.fromkeys(r["model"] for r in selected)]
    group = [(key, vals) for key, vals in group if vals]
    if group:
        fig, ax = plt.subplots(figsize=(10.2, 4.8), layout="constrained")
        positions = np.arange(len(group))
        for offset, metric, color in [(-0.18, "precision", BLUE), (0.18, "recall", TEAL)]:
            available = [[float(row[metric]) for row in vals if row[metric]] for _, vals in group]
            values = [np.mean(values) if values else np.nan for values in available]
            ax.bar(positions + offset, values, 0.36, label=metric.title(), color=color)
        ax.set(xticks=positions, xticklabels=[key.replace("_", " ") for key, _ in group],
               ylim=(0, 1.05), ylabel="Mean interval score",
               title="Hydraulic alarm precision and recall")
        ax.tick_params(axis="x", labelrotation=20, labelsize=9)
        ax.legend(frameon=False)
        footnote(fig, "SYNTHETIC  |  H1, nominal seeds  |  Blank precision marks zero predicted alarms")
        save(fig, folder, "04_hydraulic_alarm_tradeoff")


SCHEMAS = [
    ("Four research evidence tracks", "Paper audit", "Real Eurogate (Zenodo)",
     "Synthetic simulator (T2)", "UCI 447 hydraulic rig"),
    ("Original architecture", "Equipment sensors", "PLC and OPC UA", "Edge collection", "Server analytics"),
    ("Proposed architecture", "Sensors and quality flags", "Causal feature state", "Scores and policy", "Operator review"),
    ("Industrial data lifecycle", "Acquire and align", "Validate units", "Version and split", "Monitor drift"),
    ("Hydraulic circuit principle", "Reservoir", "Pump and check valve", "Accumulator and load", "Return and leakage"),
    ("Hydraulic state encoding", "Spreader bit", "Parking brake bit", "Service brake bit", "State 0 to 7"),
    ("Hydraulic anomaly scoring", "Healthy references", "State-matched sample", "Distribution distance", "Alarm decision"),
    ("Simulator thermal loop", "Load and ambient", "Power loss and cooling", "Thermal state update", "Sensor noise"),
    ("Physics-informed contribution", "Past load and ambient", "Expected temperature", "Measured minus expected", "Rolling residual features"),
    ("Grouped chronological split", "Earlier train machines", "Development thresholds", "Time and group holdout", "Frozen evaluation"),
    ("Warning timeline", "Healthy operation", "Prediction window", "First eligible alert", "Incident onset"),
    ("Proposed model lifecycle", "Offline fitting", "Replay and shadow run", "Human approval", "Monitor and roll back"),
    ("Repository execution", "Configuration and source", "Data and splits", "Predictions and metrics", "Reports and archive"),
    ("Released telemetry audit", "Verify MD5 and SHA-256", "Map the 21 features", "Collapse duplicates", "Report limits"),
]


def schemas(folder):
    folder.mkdir(parents=True, exist_ok=True)
    style()
    for index, (title, *stages) in enumerate(SCHEMAS, 1):
        fig, ax = plt.subplots(figsize=(11.8, 2.6))
        ax.set(xlim=(0, 12), ylim=(0, 2.5))
        ax.axis("off")
        ax.text(0.1, 2.13, title, fontsize=18, weight="bold")
        for j, stage in enumerate(stages):
            x = 0.1 + j * 3
            ax.add_patch(FancyBboxPatch((x, 0.69), 2.48, 0.77, boxstyle="round,pad=0.08",
                                        facecolor="#eaf4f3", edgecolor=TEAL, linewidth=1.1))
            ax.text(x + 1.24, 1.07, stage, ha="center", va="center", fontsize=10)
            if index != 1 and j < 3:
                ax.annotate("", xy=(x + 2.94, 1.07), xytext=(x + 2.59, 1.07),
                            arrowprops={"arrowstyle": "->", "color": BLUE})
        attribution = ("PAPER_REPORTED, Aslam et al. Figure 1, conceptual redrawing" if index == 2
                       else "PROPOSED_DEPLOYMENT" if index in {3, 12} else "ILLUSTRATIVE_SIMULATION")
        if index == 6:
            attribution = "PAPER_RECOMPUTED, Aslam et al. Figure 3, bit-weight schematic"
        if index == 1:
            attribution = "PAPER_PUBLISHED / PAPER_RECOMPUTED     REAL_ZENODO     SYNTHETIC_STANDARD     PUBLIC_UCI_447"
        if title.startswith("Released telemetry"):
            attribution = "REAL_ZENODO, Zenodo 10.5281/zenodo.17491864, verified workflow"
        ax.text(0.1, 0.12, attribution, fontsize=9, color="#47657a")
        save(fig, folder, f"schema_{index:02}")


DEMONSTRATIONS = [
    ("Pump pressure cycle", "Pressure rises during charging and falls as the load draws fluid."),
    ("Leakage detection", "The leaking cycle loses pressure faster in the illustrative decay segment."),
    ("CDF and quantile", "A CDF maps a sensor value to probability. A quantile reverses the mapping."),
    ("Thermal degradation", "Cooling degradation increases measured temperature above its expected trajectory."),
    ("Early-warning horizon", "The shaded interval defines which predictions can warn of the event."),
    ("Row leakage and grouped splits", "Adjacent overlapping windows can appear in both sets under row splitting."),
    ("Residual explanation replay", "Positive residuals contribute to a growing risk score in this example."),
]


def zenodo_animation(folder, path):
    if not path.is_file():
        return
    rows = pd.read_csv(path)
    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True, layout="constrained")
    for ax, columns in zip(axes, (("observed", "expected"), ("residual",), ("score",)), strict=True):
        for column, color in zip(columns, (BLUE, TEAL)):
            ax.plot(rows.position, rows[column], label=column.capitalize(), color=color)
        ax.legend(frameon=False, loc="upper right")
    axes[0].set(title="REAL_ZENODO  |  H1 inverter, incident 5", ylabel="Temperature (°C)")
    axes[1].set(ylabel="Residual (°C)")
    axes[2].set(xlabel="Archived row position (elapsed time unavailable)", ylabel="Fault score", ylim=(-.05, 1.05))
    cursors = [ax.axvline(rows.position.iloc[0], color=ORANGE, ls="--") for ax in axes]

    def update(index):
        position = rows.position.iloc[index]
        for cursor in cursors:
            cursor.set_xdata([position, position])
        label = "faulty" if rows.label.iloc[index] else "normal"
        axes[1].set_title(f"Row {position:,} · archived label {label}")

    animation = FuncAnimation(fig, update, frames=np.linspace(0, len(rows) - 1, 42, dtype=int))
    animation.save(folder / "real_eurogate_replay.gif", writer=PillowWriter(fps=7), dpi=100)
    plt.close(fig)


def animations(folder):
    folder.mkdir(parents=True, exist_ok=True)
    x = np.linspace(0, 1, 180)
    normal = np.where(x < 0.35, x / 0.35, 1 - 0.70 * (x - 0.35))
    sigmoid = 1 / (1 + np.exp(-11 * (x - 0.55)))
    series = [
        [(normal, "Pressure")],
        [(normal, "Healthy"), (normal - 0.75 * np.maximum(x - 0.35, 0), "Leakage")],
        [(sigmoid, "CDF")],
        [(0.23 + 0.32 * x, "Expected"), (0.23 + 0.32 * x + 0.42 * x**2, "Measured")],
        [(sigmoid, "Risk score")],
        [(0.15 + 0.6 * x, "Window positions")],
        [(0.1 + 0.66 * x**2, "Residual contribution"), (sigmoid, "Score")],
    ]
    font = ImageFont.truetype("arial.ttf", 18) if Path("C:/Windows/Fonts/arial.ttf").is_file() else ImageFont.load_default(size=18)
    for number, ((title, caption), lines) in enumerate(zip(DEMONSTRATIONS, series), 1):
        frames = []
        for i in np.linspace(0, len(x) - 1, 36, dtype=int):
            frame = Image.new("RGB", (800, 390), "white")
            draw = ImageDraw.Draw(frame)
            draw.text((26, 19), title, fill=NAVY, font=font)
            draw.text((26, 45), "ILLUSTRATIVE_SIMULATION", fill=TEAL, font=font)
            if number == 5:
                draw.rectangle((485, 86, 695, 292), fill="#e5f5ee")
                draw.line((695, 86, 695, 292), fill=ORANGE, width=3)
                draw.text((669, 64), "Onset", fill=ORANGE, font=font)
            draw.line((66, 88, 66, 292, 755, 292), fill=NAVY, width=2)
            if number == 6:
                for j in range(i // 5 + 1):
                    start = 69 + j * 17
                    draw.rectangle((start, 118 + (j % 5) * 26, start + 59, 134 + (j % 5) * 26),
                                   outline=BLUE if j % 2 else ORANGE, width=2)
                draw.text((495, 310), "Blue train / orange test", fill=NAVY, font=font)
            else:
                for j, (y, label) in enumerate(lines):
                    color = TEAL if j == 0 else ORANGE
                    points = [(66 + 689 * a, 290 - 185 * b) for a, b in zip(x[:i+1], y[:i+1])]
                    if len(points) > 1:
                        draw.line(points, fill=color, width=4)
                    draw.ellipse((points[-1][0] - 4, points[-1][1] - 4,
                                  points[-1][0] + 4, points[-1][1] + 4), fill=color)
                    draw.text((470 + 130 * j, 309), label, fill=color, font=font)
                if number == 3:
                    a, b = points[-1]
                    draw.line((a, 291, a, b, 67, b), fill=BLUE, width=2)
            draw.text((26, 352), caption, fill=NAVY, font=font)
            frames.append(frame)
        frames[0].save(folder / f"animation_{number:02}.gif", save_all=True,
                       append_images=frames[1:], duration=80, loop=0, optimize=True)
