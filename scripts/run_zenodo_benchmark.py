"""Run the REAL_ZENODO Eurogate Limassol benchmark and write auditable artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import zenodo


def configuration_hash(settings, seed):
    payload = json.dumps({"settings": settings, "seed": seed, "paper": zenodo.PAPER_TABLE_4},
                         sort_keys=True, default=str)
    digest = hashlib.sha256(payload.encode())
    for name in ("zenodo.py",):
        digest.update((ROOT / "src" / name).read_bytes())
    for name in ("run_zenodo_benchmark.py",):
        digest.update((ROOT / "scripts" / name).read_bytes())
    digest.update(f"{np.__version__}:{pd.__version__}:{sklearn.__version__}:{xgboost.__version__}".encode())
    return digest.hexdigest()


def mean_table(table, regime, dataset):
    chosen = table.loc[table.regime.eq(regime) & table.dataset.eq(dataset)]
    columns = ["accuracy", "precision", "recall", "f1", "macro_f1", "balanced_accuracy",
               "average_precision", "roc_auc"]
    return chosen.groupby("model")[columns].mean().round(6).to_dict(orient="index")


def write_predictions(output, table, track):
    keys = ["dataset", "regime", "model", "fold"]
    if track == "r2":
        keys.insert(2, "feature_set")
    files = []
    for values, group in table.groupby(keys, sort=False):
        experiment = "_".join([track, *map(str, values)])
        frame = group.rename(columns={"source_row": "row_id", "Incident": "incident_id",
                                      "Failure/No Failure": "y_true"})
        frame = frame[["row_id", "incident_id", "position", "y_true", "score", "predicted"]].copy()
        frame.insert(0, "experiment_id", experiment)
        frame.insert(0, "evidence", zenodo.EVIDENCE)
        path = output / "predictions" / f"{experiment}.csv.gz"
        frame.to_csv(path, index=False)
        files.append(path.relative_to(output).as_posix())
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "standard", "extended"), default="standard")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/standard")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/zenodo_17491864")
    parser.add_argument("--force", action="store_true")
    options = parser.parse_args()
    output = options.output.resolve()
    folder = output / "zenodo"
    audit_dir = output / "audit"
    summary_path = folder / "summary.json"
    settings = zenodo.PROFILES[options.profile]
    fingerprint = configuration_hash(settings, options.seed)
    provenance = zenodo.acquire(options.data)
    if summary_path.is_file() and not options.force:
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if (previous.get("configuration_sha256") == fingerprint
                and all((folder / name).is_file() for name in previous["output_files"])
                and (output / previous["audit_file"]).is_file()):
            print(f"Cached REAL_ZENODO run matches {fingerprint[:12]}; use --force to rebuild.")
            return previous
        raise FileExistsError(f"{folder} contains a previous run. Choose a new --output or use --force.")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "predictions").mkdir(exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()

    frame = zenodo.load(options.data)
    unique = zenodo.deduplicate(frame)
    audit = zenodo.audit(frame, provenance, unique)
    (audit_dir / "zenodo_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    if output == ROOT / "outputs/standard":
        root_audit = ROOT / "outputs/audit"
        root_audit.mkdir(parents=True, exist_ok=True)
        (root_audit / "zenodo_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print(f"Rows {len(frame):,}, unique {len(unique):,}, incidents {frame.Incident.nunique()}", flush=True)

    # Causal expected-temperature references are fit on healthy training rows only.
    train_full = frame[zenodo.INCIDENT] <= 4
    train_unique = unique[zenodo.INCIDENT] <= 4
    residual_full, reference_full = zenodo.expected_temperature(frame, train_full, settings["rolling_window"])
    residual_unique, reference_unique = zenodo.expected_temperature(unique, train_unique,
                                                                   settings["rolling_window"])
    sets = {
        "verbatim": zenodo.feature_sets(frame, residual_full),
        "dedup": zenodo.feature_sets(unique, residual_unique),
    }

    r1, r1_predictions = zenodo.r1_experiments(frame, unique, options.profile, options.seed, folder)
    r2, r2_predictions = zenodo.r2_experiments(frame, unique, sets, options.profile, options.seed, folder,
                                               settings["rolling_window"])

    prediction_files = [*write_predictions(folder, r1_predictions, "r1"),
                        *write_predictions(folder, r2_predictions, "r2")]

    # Paired incident bootstrap on leave-one-incident-out scores (deduplicated primary).
    bootstrap_rows, bootstrap_summary = [], {}
    for dataset, data in (("dedup", unique), ("verbatim", frame)):
        held_out = r2_predictions.loc[r2_predictions.dataset.eq(dataset)
                                      & r2_predictions.regime.eq("loio_grouped")
                                      & r2_predictions.model.eq("logistic")]
        oof = held_out.pivot(index="source_row", columns="feature_set", values="score").loc[data.source_row]
        comparisons = [("causal_residual_minus_raw", "causal_residual", "raw"),
                       ("residual_plus_raw_minus_raw", "residual_plus_raw", "raw"),
                       ("combined_no_residual_minus_raw", "combined_no_residual", "raw"),
                       ("causal_residual_minus_combined", "causal_residual", "combined_no_residual")]
        for label, first, second in comparisons:
            outcome = zenodo.cluster_bootstrap(data[zenodo.LABEL], oof[first], oof[second],
                                               data[zenodo.INCIDENT], settings["bootstrap_repeats"],
                                               options.seed)
            bootstrap_summary[f"{dataset}:{label}"] = outcome
            bootstrap_rows.extend({"dataset": dataset, "comparison": label, "replicate": index,
                                   "delta_ap": value}
                                  for index, value in enumerate(outcome["draws"]))
    bootstrap = pd.DataFrame(bootstrap_rows)
    bootstrap.insert(0, "evidence", zenodo.EVIDENCE)
    bootstrap.to_csv(folder / "bootstrap.csv", index=False)
    for outcome in bootstrap_summary.values():
        outcome.pop("draws", None)

    # Repeated shuffled-training-label null for the archived test rows.
    shuffle_rows = []
    for feature_set in ("raw", "causal_residual"):
        for model_name in ("logistic",):
            draws = zenodo.shuffle_control(
                unique, sets["dedup"][feature_set], unique[zenodo.INCIDENT] <= 4,
                unique[zenodo.INCIDENT] >= 5, model_name, settings["shuffle_repeats"],
                options.seed, options.profile)
            shuffle_rows.extend(dict(draw, feature_set=feature_set) for draw in draws)
    shuffle_frame = pd.DataFrame(shuffle_rows)
    shuffle_frame.insert(0, "evidence", zenodo.EVIDENCE)
    shuffle_frame.to_csv(folder / "shuffle.csv", index=False)
    observed = r2.loc[(r2.dataset.eq("dedup") & r2.regime.eq("paper_split")
                       & r2.feature_set.eq("causal_residual") & r2.model.eq("logistic")),
                      "average_precision"].iloc[0]
    residual_null = shuffle_frame.loc[shuffle_frame.feature_set.eq("causal_residual"), "average_precision"]
    shuffle_summary = {
        "observed_residual_ap": float(observed),
        "repeats": len(residual_null),
        "median": float(residual_null.median()),
        "low": float(residual_null.quantile(0.05)),
        "high": float(residual_null.quantile(0.95)),
        "at_or_above_observed": int((residual_null >= observed).sum()),
    }

    stress, stress_predictions = zenodo.stress_tests(unique, sets["dedup"], reference_unique, "logistic",
                                                     options.profile, options.seed)
    stress.insert(0, "evidence", zenodo.EVIDENCE)
    stress.to_csv(folder / "stress.csv", index=False)
    stress_predictions.to_csv(folder / "predictions/stress.csv.gz", index=False)
    latency = pd.DataFrame(zenodo.latency(unique, sets["dedup"]["raw"],
                                          unique[zenodo.INCIDENT] <= 4, unique[zenodo.INCIDENT] >= 5,
                                          options.seed, options.profile))
    latency.insert(0, "evidence", zenodo.EVIDENCE)
    latency.to_csv(folder / "latency.csv", index=False)

    shap = zenodo.shap_importance(unique, unique[zenodo.PAPER_FEATURES], unique[zenodo.INCIDENT] <= 4,
                                  unique[zenodo.INCIDENT] >= 5, options.seed, options.profile)
    shap.insert(0, "evidence", zenodo.EVIDENCE)
    shap.to_csv(folder / "importance.csv", index=False)

    replay = zenodo.replay_frame(unique, sets["dedup"]["causal_residual"],
                                 reference_unique["expected"], unique[zenodo.INCIDENT] <= 4,
                                 options.seed, options.profile)
    replay.insert(0, "evidence", zenodo.EVIDENCE)
    replay.to_csv(folder / "replay.csv", index=False)

    table = {}
    for dataset in ("verbatim", "dedup"):
        table[f"{dataset}_paper_split"] = mean_table(r1, "paper_split", dataset)
        table[f"{dataset}_naive_5fold"] = mean_table(r1, "naive_5fold_train", dataset)
        table[f"{dataset}_loio_grouped"] = mean_table(r1, "loio_grouped", dataset)
    r2_table = {}
    for dataset in ("verbatim", "dedup"):
        chosen = r2.loc[r2.regime.eq("paper_split") & r2.dataset.eq(dataset)]
        r2_table[dataset] = {}
        for (feature_set, model_name), group in chosen.groupby(["feature_set", "model"]):
            r2_table[dataset].setdefault(feature_set, {})[model_name] = {
                key: float(group[key].iloc[0]) for key in
                ("accuracy", "precision", "recall", "f1", "macro_f1", "balanced_accuracy",
                 "average_precision", "roc_auc", "tn", "fp", "fn", "tp")
            }
    r2_loio = {}
    for dataset in ("verbatim", "dedup"):
        chosen = r2.loc[r2.regime.eq("loio_grouped") & r2.dataset.eq(dataset) & r2.model.eq("logistic")]
        r2_loio[dataset] = {
            feature_set: {
                key: float(group[key].mean()) for key in
                ("accuracy", "f1", "balanced_accuracy", "average_precision", "roc_auc")
            }
            for feature_set, group in chosen.groupby("feature_set")
        }
    naive_minus_grouped = {}
    for dataset in ("verbatim", "dedup"):
        naive = r1.loc[(r1.regime.eq("naive_5fold_train")) & r1.dataset.eq(dataset)]
        grouped = r1.loc[(r1.regime.eq("loio_grouped")) & r1.dataset.eq(dataset)]
        naive_minus_grouped[dataset] = {
            model: {
                metric: float(naive.loc[naive.model.eq(model), metric].mean()
                              - grouped.loc[grouped.model.eq(model), metric].mean())
                for metric in ("accuracy", "precision", "recall", "f1", "macro_f1",
                               "average_precision", "roc_auc", "balanced_accuracy")
            }
            for model in zenodo.MODEL_NAMES
        }
    reproduction = {}
    for model in zenodo.MODEL_NAMES:
        display = zenodo.DISPLAY[model]
        actual = table["verbatim_paper_split"][model]
        reproduction[display] = {
            metric: {"published": zenodo.PAPER_TABLE_4[display][metric], "recomputed": actual[metric],
                     "delta": actual[metric] - zenodo.PAPER_TABLE_4[display][metric]}
            for metric in ("accuracy", "precision", "recall", "f1")
        }
    early_warning = {
        "feasible": bool(audit["structure"]["early_warning_feasible"]),
        "timestamps": False, "asset_identifier": False,
        "normal_to_faulty_transitions": int(sum(item["forward_normal_to_faulty_transitions"]
                                                for item in audit["per_incident"])),
        "faulty_to_normal_transitions": int(sum(item["backward_faulty_to_normal_transitions"]
                                                for item in audit["per_incident"])),
        "reason": audit["structure"]["early_warning_reason"],
    }
    output_files = [
        "r1_models.csv", "r2_ablation.csv", "bootstrap.csv", "shuffle.csv", "stress.csv",
        "latency.csv", "importance.csv", "replay.csv", "predictions/stress.csv.gz", *prediction_files,
    ]
    summary = {
        "evidence_category": "REAL_ZENODO", "doi": zenodo.ZENODO_DOI, "profile": options.profile,
        "seed": options.seed, "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "configuration_sha256": fingerprint,
        "dataset": audit["provenance"],
        "rows": audit["rows"], "unique_rows": audit["unique_rows"],
        "audit_file": (audit_dir / "zenodo_audit.json").relative_to(output).as_posix(),
        "r1": table, "r2": r2_table, "r2_loio": r2_loio, "reproduction_vs_table_4": reproduction,
        "naive_minus_grouped": naive_minus_grouped,
        "bootstrap": bootstrap_summary, "shuffle": shuffle_summary,
        "early_warning": early_warning,
        "stress": stress.groupby(["feature_set", "scenario"]).average_precision.mean().round(6)
        .reset_index().to_dict(orient="records"),
        "latency": latency.round(6).to_dict(orient="records"),
        "output_files": output_files,
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__},
        "warnings": [
            "No timestamps and no machine identifier in the archive.",
            "Rows contain 89% exact duplicates; the primary R2 evaluation uses 2,733 unique records.",
            "Each incident has one contiguous faulty block then one normal block; row position is a leak.",
            "The paper split is incident-held-out, but only two test incidents are available.",
            "Threshold-dependent metrics use a fixed 0.5 cut; average precision is the primary metric.",
            "Shuffled-label and bootstrap intervals are descriptive with six incident clusters.",
        ],
    }
    summary_path.write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps({
        "reproduction_rf": reproduction.get("RF"),
        "r1_verbatim": {model: round(table["verbatim_paper_split"][model]["average_precision"], 3)
                        for model in zenodo.MODEL_NAMES},
        "r1_loio": {model: round(table["dedup_loio_grouped"][model]["average_precision"], 3)
                    for model in zenodo.MODEL_NAMES},
        "r2_dedup": {name: round(values["logistic"]["average_precision"], 3)
                     for name, values in r2_table["dedup"].items()},
        "r2_loio_dedup": {name: round(values["average_precision"], 3)
                          for name, values in r2_loio["dedup"].items()},
        "shuffle": shuffle_summary,
        "early_warning": early_warning["feasible"],
    }, indent=2))
    return summary


if __name__ == "__main__":
    main()
