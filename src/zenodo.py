"""Real Eurogate Limassol telemetry track (Zenodo 10.5281/zenodo.17491864).

Acquisition, forensic schema audit, leak-free classification experiments and
the causal expected-temperature residual test live here. Every output carries
an explicit REAL_ZENODO provenance tag so the report, figures and verification
step can distinguish this track from PAPER_PUBLISHED, SYNTHETIC_STANDARD and
PUBLIC_UCI_447 evidence.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.inspection import permutation_importance
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

EVIDENCE = "REAL_ZENODO"
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]

ZENODO_RECORD = 17491864
ZENODO_DOI = "10.5281/zenodo.17491864"
ZENODO_API = f"https://zenodo.org/api/records/{ZENODO_RECORD}"
ZENODO_FILE = "inverter_overtemperature_dataset.csv"
ZENODO_FILE_MD5 = "cd12c322a97cabb10bc90aabb492b458"
ZENODO_FILE_SHA256 = "a4308fa4b10718218524e84b1037206f38fe89d8862fbd c90be6d4d86dbf764e".replace(" ", "")
ZENODO_FILE_BYTES = 1971058

INCIDENT = "Incident"
LABEL = "Failure/No Failure"
ERROR_SLOTS = ["EngineErrorSlot1", "EngineErrorSlot3", "EngineErrorSlot5"]
INVERTERS = [
    "D1InverterTemperature", "D2InverterTemperature", "D3InverterTemperature",
    "D4InverterTemperature", "H1InverterTemperature", "H2InverterTemperature",
]
MOTORS = [
    "H1MotorTemperature", "H2MotorTemperature", "D1MotorTemperature", "D2MotorTemperature",
    "D3MotorTemperature", "D4MotorTemperature",
]
LOADS = ["Hoist1SpeedReference", "Hoist1TorqueReference", "Hoist2SpeedReference", "Hoist2TorqueReference"]
NUMERIC = ["EngineTemperature", *INVERTERS, *MOTORS, *LOADS, "AmbientTemperature"]
PAPER_FEATURES = [*NUMERIC[:13], *LOADS, *ERROR_SLOTS, "AmbientTemperature"]

PAPER_TRAIN_COUNTS = {"normal": 13860, "faulty": 6350, "total": 20210}
PAPER_TEST_COUNTS = {"normal": 3947, "faulty": 1245, "total": 5192}
PAPER_TABLE_4 = {
    "ANN": {"accuracy": 0.9873, "precision": 0.975, "recall": 0.990, "f1": 0.980},
    "DT": {"accuracy": 0.9441, "precision": 0.965, "recall": 0.885, "f1": 0.915},
    "RF": {"accuracy": 0.9532, "precision": 0.970, "recall": 0.900, "f1": 0.930},
    "XGBoost": {"accuracy": 0.9532, "precision": 0.970, "recall": 0.900, "f1": 0.930},
    "GNB": {"accuracy": 0.9478, "precision": 0.970, "recall": 0.890, "f1": 0.925},
}
PROFILES = {
    "smoke": {"bootstrap_repeats": 50, "shuffle_repeats": 3, "rf_trees": 60, "xgb_trees": 80,
              "ann_epochs": 10, "naive_folds": 5, "rolling_window": 12},
    "standard": {"bootstrap_repeats": 500, "shuffle_repeats": 20, "rf_trees": 100, "xgb_trees": 300,
                 "ann_epochs": 20, "naive_folds": 5, "rolling_window": 12},
    "extended": {"bootstrap_repeats": 1000, "shuffle_repeats": 40, "rf_trees": 100, "xgb_trees": 300,
                 "ann_epochs": 20, "naive_folds": 5, "rolling_window": 12},
}
MODEL_NAMES = ("ann", "decision_tree", "random_forest", "xgboost", "gaussian_nb")
DISPLAY = {"ann": "ANN", "decision_tree": "DT", "random_forest": "RF", "xgboost": "XGBoost",
           "gaussian_nb": "GNB"}
FEATURE_SETS = (
    "raw", "combined_no_residual", "causal_residual", "residual_plus_raw",
    "position_only", "ambient_only", "position_ambient", "error_flags_only",
    "inverter_temperature_only",
)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def md5(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "md5").hexdigest()


def acquire(data_dir: Path, allow_download: bool = True) -> dict:
    """Return a verified local copy of the record, downloading it when absent."""
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / ZENODO_FILE
    metadata_path = data_dir / f"record_{ZENODO_RECORD}.json"
    if not target.is_file():
        if not allow_download:
            raise FileNotFoundError(
                f"Missing {target}. Download {ZENODO_API}/files/{ZENODO_FILE}/content and place "
                f"{ZENODO_FILE} in {data_dir}."
            )
        staging = target.with_suffix(".part")
        with urlopen(f"{ZENODO_API}/files/{ZENODO_FILE}/content", timeout=120) as response, \
                staging.open("wb") as handle:
            handle.write(response.read())
        staging.replace(target)
    if not metadata_path.is_file():
        if not allow_download:
            raise FileNotFoundError(f"Missing {metadata_path}. Fetch {ZENODO_API} and save it there.")
        with urlopen(ZENODO_API, timeout=120) as response:
            metadata_path.write_bytes(response.read())
    digest = sha256(target)
    if target.stat().st_size != ZENODO_FILE_BYTES or digest != ZENODO_FILE_SHA256:
        raise ValueError(f"Zenodo file integrity check failed for {target}")
    if md5(target) != ZENODO_FILE_MD5:
        raise ValueError(f"Zenodo MD5 mismatch for {target}")
    record = json.loads(metadata_path.read_text(encoding="utf-8"))
    entry = next(item for item in record["files"] if item["key"] == ZENODO_FILE)
    return {
        "doi": record["doi"], "record_id": record["id"], "title": record["metadata"]["title"],
        "publication_date": record["metadata"]["publication_date"], "version": "v1",
        "license": record["metadata"]["license"]["id"],
        "creators": [creator["name"] for creator in record["metadata"]["creators"]],
        "related_identifiers": record["metadata"]["related_identifiers"],
        "file": entry["key"], "bytes": target.stat().st_size, "md5": md5(target),
        "sha256": digest, "zenodo_checksum": entry["checksum"],
        "file_count": len(record["files"]), "local_path": target.as_posix(),
        "metadata_path": metadata_path.as_posix(),
    }


def canonical_error(value) -> int:
    """Parse the mixed decimal/hex error-slot encoding found in the archive."""
    text = str(value).strip()
    return int(text, 16) if text.lower().startswith("0x") else int(float(text))


def load(data_dir: Path | None = None) -> pd.DataFrame:
    data_dir = data_dir or (ROOT / "data/raw/zenodo_17491864")
    frame = pd.read_csv(data_dir / ZENODO_FILE)
    frame.insert(0, "source_row", np.arange(len(frame)))
    for column in ERROR_SLOTS:
        frame[f"{column}_raw"] = frame[column].astype(str)
        frame[column] = frame[column].map(canonical_error).astype(int)
    frame["position"] = frame.groupby(INCIDENT).cumcount()
    frame["position_fraction"] = frame["position"] / frame.groupby(INCIDENT)[INCIDENT].transform("size")
    return frame


def feature_columns() -> list[str]:
    return list(PAPER_FEATURES)


def deduplicate(frame: pd.DataFrame) -> pd.DataFrame:
    """Collapse exact duplicate telemetry records, keeping the first occurrence."""
    return frame.drop_duplicates(subset=[*feature_columns(), LABEL], keep="first").reset_index(drop=True)


def category_columns(values: pd.DataFrame) -> list[str]:
    chosen = [column for column in ERROR_SLOTS if column in values.columns]
    chosen += [column for column in values.columns
               if column not in chosen and not pd.api.types.is_numeric_dtype(values[column])]
    return chosen


def _counts(frame: pd.DataFrame) -> dict:
    labels = frame[LABEL]
    return {"normal": int((labels == 0).sum()), "faulty": int((labels == 1).sum()), "total": int(len(frame))}


def _delta(actual: int, expected: int) -> dict:
    return {"actual": int(actual), "paper": int(expected), "delta": int(actual - expected)}


def audit(frame: pd.DataFrame, provenance: dict, unique: pd.DataFrame) -> dict:
    """Forensic audit of the released archive against Aslam et al. (2025)."""
    per_incident = []
    for incident, group in frame.groupby(INCIDENT, sort=True):
        labels = group[LABEL].to_numpy()
        transitions = np.flatnonzero(labels[1:] != labels[:-1])
        transition = int(transitions[0] + 1) if len(transitions) else None
        per_incident.append({
            "incident": int(incident), "rows": int(len(group)),
            "unique_rows": int(len(unique.loc[unique[INCIDENT] == incident])),
            "normal": int((labels == 0).sum()), "faulty": int((labels == 1).sum()),
            "prevalence": float(labels.mean()),
            "ambient_values": sorted(float(value) for value in group["AmbientTemperature"].unique()),
            "label_runs": int(len(transitions) + 1), "first_label": int(labels[0]),
            "single_transition_index": transition,
            "forward_normal_to_faulty_transitions": int(((labels[:-1] == 0) & (labels[1:] == 1)).sum()),
            "backward_faulty_to_normal_transitions": int(((labels[:-1] == 1) & (labels[1:] == 0)).sum()),
        })
    training, testing = frame[frame[INCIDENT] <= 4], frame[frame[INCIDENT] >= 5]
    train_counts, test_counts = _counts(training), _counts(testing)
    original = [column for column in frame.columns
                if column not in {"source_row", "position", "position_fraction"}
                and not column.endswith("_raw")]
    duplicate_full = int(frame.duplicated(subset=original).sum())
    duplicate_features = int(frame.duplicated(subset=feature_columns()).sum())
    key_train = training[feature_columns()].astype(str).agg("|".join, axis=1)
    key_test = testing[feature_columns()].astype(str).agg("|".join, axis=1)
    missing = frame[original].isna().sum()
    constants = [column for column in feature_columns() if frame[column].nunique(dropna=False) <= 1]
    lag_similarity = {}
    lag_correlation = {}
    for incident, group in frame.groupby(INCIDENT, sort=True):
        values = group[feature_columns()].astype(str).agg("|".join, axis=1).to_numpy()
        lag_similarity[int(incident)] = float(np.mean(values[1:] == values[:-1])) if len(values) > 1 else None
        lag_correlation[int(incident)] = {
            col: float(group[col].autocorr(1)) for col in NUMERIC if group[col].nunique() > 1
        }
    scale = StandardScaler().fit(training[NUMERIC])
    neighbors = NearestNeighbors(n_neighbors=1).fit(scale.transform(training[NUMERIC]))
    distances = neighbors.kneighbors(scale.transform(testing[NUMERIC]), return_distance=True)[0][:, 0]
    error_encoding = {}
    for column in ERROR_SLOTS:
        raw = frame[f"{column}_raw"]
        error_encoding[column] = {
            "distinct_raw": int(raw.nunique()), "distinct_canonical": int(frame[column].nunique()),
            "mixed_radix": bool(raw.str.lower().str.startswith("0x").any()
                                and (~raw.str.lower().str.startswith("0x")).any()),
            "example_pairs": sorted({(str(value), canonical_error(value)) for value in raw.unique()})[:4],
        }
    label_semantics = {
        "timestamps_present": False, "machine_or_carrier_id_present": False,
        "incident_id_present": True, "fault_onset_column_present": False,
        "each_incident_has_single_block_transition": all(item["label_runs"] == 2 for item in per_incident),
        "forward_transition_present": any(item["forward_normal_to_faulty_transitions"] > 0
                                          for item in per_incident),
        "pre_onset_rows_observable": False,
        "interpretation": "Current-state (post-onset) fault windows per incident. The CSV concatenates a faulty "
                          "block before a normal block in every incident, so the released ordering contains no "
                          "normal-to-faulty transition and no observable pre-onset horizon.",
    }
    coverage = {
        "case_study_2_inverter": True, "case_study_1_hydraulic_pressure": False,
        "source_code": False, "cross_validation_fold_assignments": False,
        "preprocessing_scripts": False, "continuous_100ms_hydraulic_stream": False,
        "machine_or_carrier_identifier": False, "timestamps": False,
        "evidence": "One CSV with inverter, motor and engine temperatures, hoist speed/torque references, engine "
                    "error slots and ambient temperature. No PS1-PS4 pressure, flow, state code, timestamp, asset "
                    "identifier or code file is included in the record.",
    }
    return {
        "evidence_category": "REAL_ZENODO", "doi": ZENODO_DOI, "title": provenance["title"],
        "publication_date": provenance["publication_date"], "license": provenance["license"],
        "provenance": provenance, "coverage": coverage,
        "rows": _counts(frame), "unique_rows": _counts(unique),
        "columns": {
            "csv_column_count": len(original),
            "csv_columns": original,
            "count": int(len(feature_columns())),
            "paper_features": PAPER_FEATURES,
            "missing_paper_features": sorted(set(PAPER_FEATURES) - set(frame.columns)),
            "extra_columns": sorted(set(frame.columns) - set(PAPER_FEATURES)
                                    - {"source_row", "position", "position_fraction"}
                                    - {f"{column}_raw" for column in ERROR_SLOTS}),
            "h3_inverter_temperature_present": "H3InverterTemperature" in frame.columns,
            "paper_feature_count": len(PAPER_FEATURES),
            "archive_feature_count": len([column for column in PAPER_FEATURES if column in frame.columns]),
        },
        "paper_counts": {
            "training": {"normal": _delta(train_counts["normal"], PAPER_TRAIN_COUNTS["normal"]),
                         "faulty": _delta(train_counts["faulty"], PAPER_TRAIN_COUNTS["faulty"]),
                         "total": _delta(train_counts["total"], PAPER_TRAIN_COUNTS["total"])},
            "test": {"normal": _delta(test_counts["normal"], PAPER_TEST_COUNTS["normal"]),
                     "faulty": _delta(test_counts["faulty"], PAPER_TEST_COUNTS["faulty"]),
                     "total": _delta(test_counts["total"], PAPER_TEST_COUNTS["total"])},
            "match": "Near-reproduction. Training differs by +56 rows, test by +17 rows, and class counts by a "
                     "few dozen. The public release is the same case study, but not an exact row-level copy of "
                     "Section 5.2.",
        },
        "per_incident": per_incident,
        "duplicates": {
            "exact_duplicate_rows": duplicate_full, "duplicate_feature_rows": duplicate_features,
            "unique_rows": int(len(unique)), "duplicate_share": float(duplicate_full / len(frame)),
            "train_test_exact_feature_overlap": int(key_test.isin(set(key_train)).sum()),
            "consecutive_identical_share": lag_similarity,
            "lag1_correlation_in_archive_order": lag_correlation,
            "near_overlap_numeric_only": {
                "definition": "Distance to nearest training row using Euclidean distance on numeric channels standardized on training rows. The descriptive near-match cutoff is 0.1.",
                "test_rows_within_cutoff": int((distances <= 0.1).sum()),
                "distance_quantiles": dict(zip(("min", "q05", "median"), np.quantile(distances, [0, .05, .5]))),
            },
            "note": "Consecutive identical runs dominate. The archive appears to hold repeated sensor records or a "
                    "shared row grid; rows are not independent observations.",
        },
        "missingness": {"missing_cells": int(missing.sum()),
                        "rate_by_column": (missing / len(frame)).to_dict(),
                        "columns_with_missing": sorted(missing[missing.gt(0)].index.tolist()),
                        "constant_columns": constants},
        "units": {"documented_in_archive": False,
                  "temperatures": "degrees Celsius (paper prose; not stated in the CSV)",
                  "hoist_references": "raw PLC reference units (rpm/Nm not stated)",
                  "ambient": "degrees Celsius from the on-site weather station"},
        "error_slots": error_encoding,
        "ambient": {"distinct_values": sorted(float(v) for v in frame["AmbientTemperature"].unique()),
                    "constant_within_incident": bool(frame.groupby(INCIDENT)["AmbientTemperature"].nunique().le(1).all()),
                    "note": "Ambient is constant inside each incident except incident 4 (11.5 and 12.5 C)."},
        "structure": {"ordering": "Rows are grouped by incident; each incident has one contiguous faulty block "
                                  "followed by one contiguous normal block.",
                      "label_semantics": label_semantics, "early_warning_feasible": False,
                      "early_warning_reason": "No timestamp, no asset identifier and no normal-to-faulty "
                                              "transition. A prospective pre-onset horizon cannot be reconstructed."},
        "checks": {
            "sha256_verified": True,
            "row_count_within_1_percent_of_paper": abs(len(frame) - PAPER_TRAIN_COUNTS["total"]
                                                        - PAPER_TEST_COUNTS["total"]) / (
                PAPER_TRAIN_COUNTS["total"] + PAPER_TEST_COUNTS["total"]) < 0.01,
            "all_21_paper_features_present": set(PAPER_FEATURES) <= set(frame.columns),
            "h3_reference_confirmed_absent": "H3InverterTemperature" not in frame.columns,
            "no_timestamp": True, "no_machine_identifier": True,
            "unique_record_count": int(len(unique)),
        },
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "software": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
    }


def preprocessing(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("flags", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ])


def metrics(y, score, threshold: float = 0.5) -> dict:
    y, score = np.asarray(y), np.asarray(score)
    predicted = (score >= threshold).astype(int)
    tn, fp, fn, tp = (int(value) for value in confusion_matrix(y, predicted, labels=[0, 1]).ravel())
    binary = np.unique(y).size == 2
    recall = tp / (tp + fn) if (tp + fn) else None
    specificity = tn / (tn + fp) if (tn + fp) else None
    return {
        "n": int(len(y)), "positive": int(tp + fn), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tp + tn) / len(y) if len(y) else None,
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": recall, "specificity": specificity,
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)) if binary else None,
        "macro_precision": float(precision_score(y, predicted, average="macro", zero_division=0)) if binary else None,
        "macro_recall": float(recall_score(y, predicted, average="macro", zero_division=0)) if binary else None,
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)) if binary else None,
        "average_precision": float(average_precision_score(y, score)) if binary else None,
        "pr_auc": float(average_precision_score(y, score)) if binary else None,
        "roc_auc": float(roc_auc_score(y, score)) if binary else None,
    }


def estimator(name: str, seed: int, profile: str = "standard"):
    settings = PROFILES.get(profile, PROFILES["standard"])
    if name == "ann":
        return MLPClassifier(hidden_layer_sizes=(128,), batch_size=64, max_iter=settings["ann_epochs"],
                             solver="adam", random_state=seed, early_stopping=False)
    if name == "decision_tree":
        return DecisionTreeClassifier(ccp_alpha=0.001, criterion="gini", max_depth=None, min_samples_leaf=1,
                                      min_samples_split=2, splitter="random", random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=settings["rf_trees"], criterion="entropy", max_features=10,
                                      max_depth=None, min_samples_leaf=1, min_samples_split=2,
                                      random_state=seed, n_jobs=1)
    if name == "xgboost":
        return xgboost.XGBClassifier(n_estimators=settings["xgb_trees"], max_depth=3, learning_rate=0.1,
                                     colsample_bytree=0.6, subsample=0.6, n_jobs=1, random_state=seed,
                                     eval_metric="logloss")
    if name == "gaussian_nb":
        return GaussianNB(var_smoothing=1.0)
    if name == "logistic":
        return LogisticRegression(C=1.0, max_iter=500, random_state=seed)
    raise ValueError(name)


def fit_scores(data: pd.DataFrame, values: pd.DataFrame, train, test, model_name: str, seed: int,
               profile: str) -> tuple[np.ndarray, object]:
    categorical = category_columns(values)
    numeric = [column for column in values.columns if column not in categorical]
    model = make_pipeline(preprocessing(numeric, categorical), estimator(model_name, seed, profile))
    model.fit(values.loc[train], data.loc[train, LABEL])
    return model.predict_proba(values.loc[test])[:, 1], model


def r1_experiments(frame: pd.DataFrame, unique: pd.DataFrame, profile: str, seed: int,
                   output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """R1: paper split, naive row CV and grouped incident CV for the five models."""
    from sklearn.model_selection import StratifiedKFold

    rows, predictions = [], []
    for dataset_name, data in (("verbatim", frame), ("dedup", unique)):
        train, test = data[INCIDENT] <= 4, data[INCIDENT] >= 5
        for name in MODEL_NAMES:
            score, _ = fit_scores(data, data[NUMERIC + ERROR_SLOTS], train, test, name, seed, profile)
            rows.append({"regime": "paper_split", "dataset": dataset_name, "fold": "outer", "model": name,
                         "display": DISPLAY[name], "threshold": 0.5, "train_rows": int(train.sum()),
                         "test_rows": int(test.sum()), **metrics(data.loc[test, LABEL], score, 0.5)})
            scored = data.loc[test, ["source_row", INCIDENT, "position", LABEL]].copy()
            scored["score"], scored["predicted"] = score, (score >= 0.5).astype(int)
            scored["dataset"], scored["regime"], scored["model"] = dataset_name, "paper_split", name
            scored["fold"] = "outer"
            predictions.append(scored)

        splitter = StratifiedKFold(n_splits=PROFILES[profile]["naive_folds"], shuffle=True, random_state=seed)
        y = data[LABEL]
        for name in MODEL_NAMES:
            for fold, (fit_index, test_index) in enumerate(splitter.split(data.loc[train], y[train])):
                fit_index, test_index = data.index[train][fit_index], data.index[train][test_index]
                score, _ = fit_scores(data, data[NUMERIC + ERROR_SLOTS], fit_index, test_index, name, seed, profile)
                rows.append({"regime": "naive_5fold_train", "dataset": dataset_name, "fold": fold, "model": name,
                             "display": DISPLAY[name], "threshold": 0.5, "train_rows": len(fit_index),
                             "test_rows": len(test_index), **metrics(y.loc[test_index], score, 0.5)})
                scored = data.loc[test_index, ["source_row", INCIDENT, "position", LABEL]].copy()
                scored["score"], scored["predicted"] = score, (score >= 0.5).astype(int)
                scored["dataset"], scored["regime"], scored["model"] = dataset_name, "naive_5fold_train", name
                scored["fold"] = fold
                predictions.append(scored)

        for name in MODEL_NAMES:
            for incident in sorted(data[INCIDENT].unique()):
                fit_mask, test_mask = data[INCIDENT].ne(incident), data[INCIDENT].eq(incident)
                score, _ = fit_scores(data, data[NUMERIC + ERROR_SLOTS], fit_mask, test_mask, name, seed, profile)
                rows.append({"regime": "loio_grouped", "dataset": dataset_name, "fold": int(incident),
                             "model": name, "display": DISPLAY[name], "threshold": 0.5,
                             "train_rows": int(fit_mask.sum()), "test_rows": int(test_mask.sum()),
                             **metrics(data.loc[test_mask, LABEL], score, 0.5)})
                scored = data.loc[test_mask, ["source_row", INCIDENT, "position", LABEL]].copy()
                scored["score"], scored["predicted"] = score, (score >= 0.5).astype(int)
                scored["dataset"], scored["regime"], scored["model"] = dataset_name, "loio_grouped", name
                scored["fold"] = int(incident)
                predictions.append(scored)
    table = pd.DataFrame(rows)
    table.insert(0, "evidence", EVIDENCE)
    table.to_csv(output / "r1_models.csv", index=False)
    return table, pd.concat(predictions, ignore_index=True)


RESIDUAL_FEATURE_SETS = ("causal_residual", "residual_plus_raw")


def expected_temperature(frame: pd.DataFrame, train_mask, window: int, models=None) -> tuple[pd.DataFrame, dict]:
    """Fit strictly causal healthy expected-temperature models on training rows only."""
    healthy = train_mask & frame[LABEL].eq(0)
    load = frame[LOADS + ["AmbientTemperature"]].astype(float)
    if models is None:
        models = {}
        for column in INVERTERS:
            model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                  PolynomialFeatures(degree=2, include_bias=False),
                                  StandardScaler(), Ridge(alpha=10.0))
            model.fit(load.loc[healthy], frame.loc[healthy, column])
            models[column] = model
    expected = {column: model.predict(load) for column, model in models.items()}
    expected_frame = pd.DataFrame(expected, index=frame.index)
    residual = (frame[INVERTERS].astype(float) - expected_frame).add_suffix("_residual")
    features = pd.DataFrame(index=frame.index)
    features["residual_max"] = residual.max(axis=1)
    features["residual_mean"] = residual.mean(axis=1)
    features["residual_abs_max"] = residual.abs().max(axis=1)
    series = residual["H1InverterTemperature_residual"]
    features["residual_max_trailing"] = series.groupby(frame[INCIDENT]).transform(
        lambda values: values.shift(1).rolling(window, min_periods=1).mean())
    features["residual_max_gradient"] = series.groupby(frame[INCIDENT]).transform(lambda values: values.diff())
    return pd.concat([features, residual], axis=1), {
        "models": models, "expected": expected_frame, "window": window, "fit_rows": int(healthy.sum())}


def feature_sets(frame: pd.DataFrame, residual: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Explicit production feature allow-lists; identifiers and labels are excluded."""
    numeric = [column for column in NUMERIC if column in frame.columns]
    categorical = [column for column in ERROR_SLOTS if column in frame.columns]
    raw = frame[numeric].copy()
    above = pd.DataFrame(index=frame.index)
    for column in [*INVERTERS, *MOTORS, "EngineTemperature"]:
        above[f"{column}_above_ambient"] = (frame[column].astype(float)
                                            - frame["AmbientTemperature"].astype(float))
    combined = pd.concat([raw, above], axis=1)
    operating = frame[["AmbientTemperature", *LOADS]].astype(float)
    residual_block = residual[[
        "residual_max", "residual_mean", "residual_abs_max", "residual_max_trailing",
        "residual_max_gradient", *[f"{column}_residual" for column in INVERTERS]]].copy()
    return {
        "raw": raw,
        "combined_no_residual": combined,
        "causal_residual": pd.concat([operating, residual_block], axis=1),
        "residual_plus_raw": pd.concat([raw, residual_block], axis=1),
        "position_only": frame[["position_fraction"]].astype(float),
        "ambient_only": frame[["AmbientTemperature"]].astype(float),
        "position_ambient": frame[["position_fraction", "AmbientTemperature"]].astype(float),
        "error_flags_only": frame[categorical].copy(),
        "inverter_temperature_only": frame[INVERTERS].astype(float),
    }


def fold_feature_set(data: pd.DataFrame, static: dict, feature_set: str, fit_mask, window: int):
    """Return a leak-free feature block; residual sets refit on the fold's training rows."""
    if feature_set not in RESIDUAL_FEATURE_SETS:
        return static[feature_set]
    residual, _ = expected_temperature(data, fit_mask, window)
    return feature_sets(data, residual)[feature_set]


def r2_experiments(frame: pd.DataFrame, unique: pd.DataFrame, sets: dict, profile: str, seed: int,
                   output: Path, window: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """R2: residual ablation and controls on the archived rows."""
    rows, predictions = [], []
    for dataset_name, data in (("dedup", unique), ("verbatim", frame)):
        local = sets[dataset_name]
        train, test = data[INCIDENT] <= 4, data[INCIDENT] >= 5
        for feature_set in FEATURE_SETS:
            for model_name in ("logistic", "xgboost"):
                values = fold_feature_set(data, local, feature_set, train, window)
                score, _ = fit_scores(data, values, train, test, model_name, seed, profile)
                rows.append({"dataset": dataset_name, "regime": "paper_split", "fold": "outer",
                             "feature_set": feature_set, "model": model_name, "threshold": 0.5,
                             "train_rows": int(train.sum()), "test_rows": int(test.sum()),
                             **metrics(data.loc[test, LABEL], score, 0.5)})
                scored = data.loc[test, ["source_row", INCIDENT, "position", LABEL]].copy()
                scored["score"], scored["predicted"] = score, (score >= 0.5).astype(int)
                scored["dataset"], scored["regime"] = dataset_name, "paper_split"
                scored["feature_set"], scored["model"] = feature_set, model_name
                scored["fold"] = "outer"
                predictions.append(scored)
            for incident in sorted(data[INCIDENT].unique()):
                fit_mask, test_mask = data[INCIDENT].ne(incident), data[INCIDENT].eq(incident)
                values = fold_feature_set(data, local, feature_set, fit_mask, window)
                for model_name in ("logistic", "xgboost"):
                    score, _ = fit_scores(data, values, fit_mask, test_mask, model_name, seed, profile)
                    rows.append({"dataset": dataset_name, "regime": "loio_grouped", "fold": int(incident),
                                 "feature_set": feature_set, "model": model_name, "threshold": 0.5,
                                 "train_rows": int(fit_mask.sum()), "test_rows": int(test_mask.sum()),
                                 **metrics(data.loc[test_mask, LABEL], score, 0.5)})
                    scored = data.loc[test_mask, ["source_row", INCIDENT, "position", LABEL]].copy()
                    scored["score"], scored["predicted"] = score, (score >= 0.5).astype(int)
                    scored["dataset"], scored["regime"] = dataset_name, "loio_grouped"
                    scored["feature_set"], scored["model"], scored["fold"] = feature_set, model_name, int(incident)
                    predictions.append(scored)
    table = pd.DataFrame(rows)
    table.insert(0, "evidence", EVIDENCE)
    table.to_csv(output / "r2_ablation.csv", index=False)
    return table, pd.concat(predictions, ignore_index=True)


def oof_scores(data: pd.DataFrame, values, model_name: str, seed: int, profile: str) -> pd.Series:
    """Out-of-fold scores; pass a callable to rebuild leak-free features per fold."""
    result = pd.Series(np.nan, index=data.index, dtype=float)
    for incident in sorted(data[INCIDENT].unique()):
        fit_mask, test_mask = data[INCIDENT].ne(incident), data[INCIDENT].eq(incident)
        fold_values = values(fit_mask) if callable(values) else values
        score, _ = fit_scores(data, fold_values, fit_mask, test_mask, model_name, seed, profile)
        result.loc[test_mask] = score
    return result


def cluster_bootstrap(labels, first, second, clusters, repeats, seed) -> dict:
    """Paired AP difference resampling whole incidents (the independent unit)."""
    labels, first, second = map(np.asarray, (labels, first, second))
    clusters = np.asarray(clusters)
    unique = np.unique(clusters)
    rng = np.random.default_rng(seed)
    observed = float(average_precision_score(labels, first) - average_precision_score(labels, second))
    draws = []
    for _ in range(repeats):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        index = np.concatenate([np.flatnonzero(clusters == value) for value in chosen])
        sample = labels[index]
        if np.unique(sample).size < 2:
            continue
        draws.append(float(average_precision_score(sample, first[index])
                           - average_precision_score(sample, second[index])))
    return {"observed": observed, "replicates": len(draws),
            "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))] if draws else None,
            "median": float(np.median(draws)) if draws else None,
            "draws": [float(value) for value in draws]}


def shuffle_control(data: pd.DataFrame, values: pd.DataFrame, train, test, model_name: str,
                    repeats: int, seed: int, profile: str) -> list[dict]:
    """Repeated shuffled-training-label null evaluated on the frozen test rows."""
    y = data[LABEL]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 4407]))
    categorical = category_columns(values)
    numeric = [column for column in values.columns if column not in categorical]
    rows = []
    for replicate in range(repeats):
        shuffled = y.copy()
        shuffled.loc[train] = rng.permutation(y.loc[train].to_numpy())
        model = make_pipeline(preprocessing(numeric, categorical), estimator(model_name, seed, profile))
        model.fit(values.loc[train], shuffled.loc[train])
        score = model.predict_proba(values.loc[test])[:, 1]
        rows.append({"replicate": replicate, "model": model_name,
                     "average_precision": float(average_precision_score(y.loc[test], score))})
    return rows


def corrupt(values: pd.DataFrame, scenario: str, train_values: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Apply one of seven frozen test-time corruptions to production features."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 991]))
    frame = values.copy()
    numeric = [column for column in frame.columns if pd.api.types.is_numeric_dtype(frame[column])
               and column not in ERROR_SLOTS]
    temperatures = [column for column in numeric if "Temperature" in column]
    if scenario == "noise":
        for column in numeric:
            scale = float(np.nanstd(train_values[column])) or 1.0
            frame[column] = frame[column] + rng.normal(0, 0.05 * scale, size=len(frame))
    elif scenario == "missing":
        frame[numeric] = frame[numeric].mask(rng.random(frame[numeric].shape) < 0.10)
    elif scenario == "dropout":
        chosen = rng.choice(numeric, size=max(1, int(round(0.20 * len(numeric)))), replace=False)
        frame[list(chosen)] = np.nan
    elif scenario == "unavailable":
        critical = [column for column in [*INVERTERS, *ERROR_SLOTS] if column in frame.columns]
        frame[critical] = np.nan
    elif scenario == "drift":
        for column in temperatures:
            frame[column] = frame[column] + 2.0
        for column in LOADS:
            if column in frame:
                frame[column] = frame[column] * 1.05
    elif scenario == "freeze":
        block = pd.Series(np.arange(len(frame)), index=frame.index) // 5
        frozen = frame.groupby(block.to_numpy()).transform("first")
        share = rng.random(len(frame)) < 0.20
        frame.loc[share, numeric] = frozen.loc[share, numeric]
    elif scenario == "physical_shift":
        for column in temperatures:
            if column == "AmbientTemperature":
                continue
            frame[column] = frame["AmbientTemperature"] + 1.15 * (frame[column] - frame["AmbientTemperature"])
        for column in LOADS:
            if column in frame:
                frame[column] = frame[column] * 1.10
    else:
        raise ValueError(scenario)
    return frame


def stress_tests(data: pd.DataFrame, values_map: dict[str, pd.DataFrame], reference: dict, model_name: str,
                 profile: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = data[INCIDENT] <= 4, data[INCIDENT] >= 5
    rows, predictions = [], []
    scenarios = ("noise", "missing", "dropout", "unavailable", "drift", "freeze", "physical_shift")
    sensors = data[NUMERIC + ERROR_SLOTS]
    held_out = data.loc[test]
    altered = {}
    for scenario in scenarios:
        changed = held_out.copy()
        changed[sensors.columns] = corrupt(sensors.loc[test], scenario, sensors.loc[train], seed)
        residual, _ = expected_temperature(changed, ~test.loc[test], reference["window"], reference["models"])
        altered[scenario] = feature_sets(changed, residual)
    for feature_set in ("raw", "causal_residual"):
        values = values_map[feature_set]
        score, model = fit_scores(data, values, train, test, model_name, seed, profile)
        nominal = metrics(held_out[LABEL], score)
        scores = {"nominal": score}
        scores.update({scenario: model.predict_proba(block[feature_set])[:, 1]
                       for scenario, block in altered.items()})
        for scenario, value in scores.items():
            outcome = metrics(held_out[LABEL], value)
            rows.append({"scenario": scenario, "feature_set": feature_set, "model": model_name,
                         "average_precision": outcome["average_precision"], "f1": outcome["f1"],
                         "delta_ap_vs_nominal": outcome["average_precision"] - nominal["average_precision"]})
            predictions.append(pd.DataFrame({"evidence": EVIDENCE, "scenario": scenario,
                                             "feature_set": feature_set, "model": model_name,
                                             "row_id": held_out.source_row, "y_true": held_out[LABEL], "score": value}))
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)


def latency(data: pd.DataFrame, values: pd.DataFrame, train, test, seed: int, profile: str) -> list[dict]:
    import pickle
    rows, sample = [], values.loc[test].iloc[:1]
    for model_name in ("logistic", "xgboost"):
        categorical = category_columns(values)
        numeric = [column for column in values.columns if column not in categorical]
        model = make_pipeline(preprocessing(numeric, categorical), estimator(model_name, seed, profile))
        model.fit(values.loc[train], data.loc[train, LABEL])
        model.predict_proba(sample)
        times = []
        for _ in range(200):
            tick = time.perf_counter_ns()
            model.predict_proba(sample)
            times.append((time.perf_counter_ns() - tick) / 1e6)
        payload = pickle.dumps(model)
        rows.append({"model": model_name, "median_ms": float(np.median(times)),
                     "p95_ms": float(np.quantile(times, 0.95)), "serialized_kb": len(payload) / 1024,
                     "scope": "one raw row, preprocessing plus score"})
    return rows


def shap_importance(data: pd.DataFrame, values: pd.DataFrame, train, test, seed: int,
                    profile: str) -> pd.DataFrame:
    """Exact TreeSHAP for XGBoost via pred_contribs (no external shap dependency)."""
    categorical = category_columns(values)
    numeric = [column for column in values.columns if column not in categorical]
    transform = preprocessing(numeric, categorical)
    model = xgboost.XGBClassifier(n_estimators=PROFILES[profile]["xgb_trees"], max_depth=3, learning_rate=0.1,
                                  colsample_bytree=0.6, subsample=0.6, n_jobs=1, random_state=seed,
                                  eval_metric="logloss")
    matrix = transform.fit_transform(data.loc[train, numeric + categorical])
    model.fit(matrix, data.loc[train, LABEL])
    test_matrix = transform.transform(data.loc[test, numeric + categorical])
    contribs = model.get_booster().predict(xgboost.DMatrix(test_matrix), pred_contribs=True)
    names = list(transform.get_feature_names_out())
    table = pd.DataFrame({"method": "TreeSHAP", "feature": names,
                          "importance": np.abs(contribs[:, :-1]).mean(axis=0)})
    table = table.sort_values("importance", ascending=False).reset_index(drop=True)
    table["rank"] = np.arange(1, len(table) + 1)
    _, pipeline = fit_scores(data, values, train, test, "xgboost", seed, profile)
    importance = permutation_importance(pipeline, values.loc[test], data.loc[test, LABEL],
                                        scoring="average_precision", n_repeats=10, random_state=seed)
    permuted = pd.DataFrame({"method": "Permutation AP decrease", "feature": values.columns,
                             "importance": importance.importances_mean,
                             "std": importance.importances_std})
    permuted = permuted.sort_values("importance", ascending=False)
    permuted["rank"] = np.arange(1, len(permuted) + 1)
    return pd.concat([table, permuted], ignore_index=True)


def replay_frame(data: pd.DataFrame, values: pd.DataFrame, expected: pd.DataFrame, train, seed: int,
                 profile: str) -> pd.DataFrame:
    """Archived incident 5 trajectory: observed and causal expected H1 temperature plus score."""
    score, _ = fit_scores(data, values, train, data[INCIDENT].eq(5), "logistic", seed, profile)
    test = data[INCIDENT].eq(5)
    result = data.loc[test, ["source_row", "position", LABEL]].copy()
    result["incident"] = data.loc[test, INCIDENT].to_numpy()
    result["observed"] = data.loc[test, "H1InverterTemperature"].to_numpy()
    result["expected"] = expected.loc[test, "H1InverterTemperature"].to_numpy()
    result["residual"] = result["observed"] - result["expected"]
    result["score"] = score
    result["label"] = data.loc[test, LABEL].to_numpy()
    return result
