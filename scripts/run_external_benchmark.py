"""Run the frozen E12 hydraulic test-rig condition benchmark."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
import platform
import shutil
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip"
DOI = "10.24432/C5CW21"
SOURCE_SHA256 = "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2"
SEED = 42
ROWS = 2205
PHASES = 6
GAP = 15
BOOTSTRAP_REPLICATES = 1000
BLOCK_LENGTH = 30
SENSOR_RATES = {"PS1": 100, "PS2": 100, "PS3": 100, "PS4": 100, "FS1": 10, "FS2": 10}
MODEL_SETTINGS = {
    "n_estimators": 250,
    "min_samples_leaf": 5,
    "max_features": 0.7,
    "class_weight": "balanced_subsample",
    "random_state": SEED,
    "n_jobs": 1,
}
PARAMETERS = {
    "train_fraction": 0.55,
    "validation_end_fraction": 0.75,
    "gap_cycles": GAP,
    "phase_bins": PHASES,
    "ridge_alpha": 10,
    "bootstrap_block_cycles": BLOCK_LENGTH,
    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
    "seed": SEED,
    "random_forest": MODEL_SETTINGS,
}


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def acquire(archive: Path) -> None:
    if archive.is_file() and archive.stat().st_size > 0:
        return
    archive.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=archive.parent, suffix=".part", delete=False) as file:
        staging = Path(file.name)
    try:
        with urlopen(SOURCE, timeout=120) as response, staging.open("wb") as file:
            shutil.copyfileobj(response, file)
        if file_hash(staging) != SOURCE_SHA256:
            raise ValueError("Official UCI download differs from the pinned E12 archive")
        staging.replace(archive)
    finally:
        staging.unlink(missing_ok=True)


def read_cycle_features(archive: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means, deviations = [], []
    with ZipFile(archive) as zipped:
        member_paths = {Path(name).name: name for name in zipped.namelist()}
        with zipped.open(member_paths["profile.txt"]) as data:
            profile = np.loadtxt(data, dtype=np.int16)
        if profile.shape != (ROWS, 5) or not np.isin(profile[:, 2], [0, 1, 2]).all():
            raise ValueError("Unexpected UCI profile shape or pump leakage codes")
        for name, rate in SENSOR_RATES.items():
            with zipped.open(member_paths[f"{name}.txt"]) as data:
                readings = np.loadtxt(data, dtype=np.float32)
            if readings.shape != (ROWS, rate * 60) or not np.isfinite(readings).all():
                raise ValueError(f"Unexpected readings for {name}")
            blocks = readings.reshape(ROWS, PHASES, -1)
            means.append(blocks.mean(axis=2, dtype=np.float64))
            deviations.append(blocks.std(axis=2, dtype=np.float64))
    return np.stack(means, axis=2), np.stack(deviations, axis=2), profile[:, 2]


def split_cycles(n: int) -> dict[str, np.ndarray]:
    train_end = int(n * PARAMETERS["train_fraction"])
    validation_end = int(n * PARAMETERS["validation_end_fraction"])
    return {
        "train": np.arange(train_end),
        "gap_1": np.arange(train_end, train_end + GAP),
        "validation": np.arange(train_end + GAP, validation_end),
        "gap_2": np.arange(validation_end, validation_end + GAP),
        "test": np.arange(validation_end + GAP, n),
    }


def summarize_residuals(residuals: np.ndarray) -> np.ndarray:
    return np.column_stack((
        residuals.mean(axis=1),
        np.sqrt(np.mean(residuals**2, axis=1)),
        residuals.std(axis=1),
        np.max(np.abs(residuals), axis=1),
    ))


def feature_sets(
    means: np.ndarray, deviations: np.ndarray, healthy_train: np.ndarray
) -> tuple[dict[str, np.ndarray], list[list[float]]]:
    raw = np.column_stack((means.reshape(ROWS, -1), deviations.reshape(ROWS, -1)))
    pressure = means[:, :, :4]
    flow = means[:, :, 4:]
    phase_expected = pressure[healthy_train].mean(axis=0)
    conditioned_expected = np.empty_like(pressure)
    for phase in range(PHASES):
        pipeline = make_pipeline(StandardScaler(), Ridge(alpha=PARAMETERS["ridge_alpha"]))
        pipeline.fit(flow[healthy_train, phase], pressure[healthy_train, phase])
        conditioned_expected[:, phase] = pipeline.predict(flow[:, phase])
    return {
        "raw": raw,
        "phase_residual": np.column_stack((raw, summarize_residuals(pressure - phase_expected))),
        "phase_load_residual": np.column_stack((
            raw, summarize_residuals(pressure - conditioned_expected)
        )),
    }, phase_expected.tolist()


def choose_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    if np.unique(labels).size == 1:
        return 0.5
    choices = np.unique(np.r_[0.0, scores, 0.5, 1.0, np.nextafter(1.0, 2.0)])
    return float(max(
        choices,
        key=lambda cutoff: (
            balanced_accuracy_score(labels, scores >= cutoff),
            -abs(cutoff - 0.5),
            cutoff,
        ),
    ))


def evaluate(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    classes_present = np.unique(labels).size == 2
    return {
        "average_precision": average_precision_score(labels, scores) if classes_present else None,
        "roc_auc": roc_auc_score(labels, scores) if classes_present else None,
        "balanced_accuracy": balanced_accuracy_score(labels, predicted) if classes_present else None,
        "precision": precision_score(labels, predicted, zero_division=0),
        "recall": recall_score(labels, predicted, zero_division=0),
        "f1": f1_score(labels, predicted, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def paired_difference(
    labels: np.ndarray, baseline: np.ndarray, proposed: np.ndarray
) -> dict:
    if np.unique(labels).size < 2:
        return {"observed": None, "ci95": None, "replicates_retained": 0}
    rng = np.random.default_rng(SEED)
    offsets = np.arange(BLOCK_LENGTH)
    blocks = (len(labels) + BLOCK_LENGTH - 1) // BLOCK_LENGTH
    differences = []
    for _ in range(BOOTSTRAP_REPLICATES):
        start = rng.integers(0, len(labels), size=blocks)
        chosen = ((start[:, None] + offsets) % len(labels)).ravel()[:len(labels)]
        sampled = labels[chosen]
        if np.unique(sampled).size == 2:
            differences.append(
                average_precision_score(sampled, proposed[chosen])
                - average_precision_score(sampled, baseline[chosen])
            )
    return {
        "observed": average_precision_score(labels, proposed) - average_precision_score(labels, baseline),
        "ci95": np.quantile(differences, [0.025, 0.975]).tolist() if differences else None,
        "replicates_retained": len(differences),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def benchmark(archive: Path, output: Path) -> dict:
    start = perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    acquire(archive)
    archive_digest = file_hash(archive)
    if archive_digest != SOURCE_SHA256:
        raise ValueError(f"Pinned UCI archive SHA-256 mismatch: {archive}")
    means, deviations, severity = read_cycle_features(archive)
    labels = (severity > 0).astype(np.int8)
    splits = split_cycles(len(labels))
    train, validation, test = (splits[name] for name in ("train", "validation", "test"))
    if np.unique(labels[train]).size < 2:
        raise ValueError("Frozen E12 training split lacks either healthy or leaky cycles")
    healthy_train = train[labels[train] == 0]
    with threadpool_limits(limits=1):
        features, phase_reference = feature_sets(means, deviations, healthy_train)
    configuration_hash = sha256(json.dumps(PARAMETERS, sort_keys=True).encode()).hexdigest()
    script_hash = file_hash(Path(__file__))
    result = {
        "experiment_id": "E12",
        "category": "PUBLIC_DATASET_BENCHMARK",
        "status": "executed",
        "run_started_utc": started_utc,
        "dataset_doi": DOI,
        "dataset_url": SOURCE,
        "dataset_sha256": archive_digest,
        "configuration_sha256": configuration_hash,
        "script_sha256": script_hash,
        "dataset": "UCI 447 Condition Monitoring of Hydraulic Systems",
        "task": "Current pump leakage detection upon completion of a 60-second test-rig cycle",
        "parameters": PARAMETERS,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "hardware": {"platform": platform.platform(), "machine": platform.machine()},
        "splits": {
            name: {
                "cycle_first": int(rows[0] + 1),
                "cycle_last": int(rows[-1] + 1),
                "n": len(rows),
                "healthy": int(np.sum(severity[rows] == 0)),
                "weak": int(np.sum(severity[rows] == 1)),
                "severe": int(np.sum(severity[rows] == 2)),
            }
            for name, rows in splits.items()
        },
        "models": {},
        "healthy_train_cycle_count": len(healthy_train),
        "healthy_pressure_reference_bar": phase_reference,
        "prediction_file": "predictions.csv",
        "split_file": "splits.csv",
        "warnings": [
            "Single apparatus and one intervention sequence.",
            "Cycle order comes from row numbering, without individual timestamps.",
            "Positive labels are imposed contemporaneous leakage states.",
            "Flow proxies may mediate effects of pump degradation.",
        ],
    }
    predictions, test_scores = [], {}
    for kind, values in features.items():
        model = RandomForestClassifier(**MODEL_SETTINGS)
        fit_start = perf_counter()
        with threadpool_limits(limits=1):
            model.fit(values[train], labels[train])
        fit_seconds = perf_counter() - fit_start
        validation_scores = model.predict_proba(values[validation])[:, 1]
        threshold = choose_threshold(labels[validation], validation_scores)
        inference_start = perf_counter()
        scores = model.predict_proba(values[test])[:, 1]
        inference_seconds = perf_counter() - inference_start
        test_scores[kind] = scores
        experiment_id = f"E12-{kind}"
        result["models"][kind] = {
            "experiment_id": experiment_id,
            "feature_count": values.shape[1],
            "fit_seconds": fit_seconds,
            "test_batch_inference_seconds": inference_seconds,
            "threshold": threshold,
            "validation": evaluate(labels[validation], validation_scores, threshold),
            "test": evaluate(labels[test], scores, threshold),
        }
        for split, rows, probabilities in (
            ("validation", validation, validation_scores), ("test", test, scores)
        ):
            predictions.extend({
                "experiment_id": experiment_id,
                "split": split,
                "cycle_id": int(row + 1),
                "leakage_severity": int(severity[row]),
                "label": int(labels[row]),
                "score": float(score),
                "predicted": int(score >= threshold),
            } for row, score in zip(rows, probabilities, strict=True))
    result["paired_ap_difference_phase_load_minus_raw"] = paired_difference(
        labels[test], test_scores["raw"], test_scores["phase_load_residual"]
    )
    result["elapsed_seconds"] = perf_counter() - start
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "splits.csv", [
        {"cycle_id": int(row + 1), "split": name}
        for name, rows in splits.items()
        for row in rows
    ])
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/external/uci_447.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/external")
    arguments = parser.parse_args()
    result = benchmark(arguments.archive, arguments.output)
    print(json.dumps({
        "test_average_precision": {
            name: model["test"]["average_precision"] for name, model in result["models"].items()
        },
        "paired_ap_difference_phase_load_minus_raw": result["paired_ap_difference_phase_load_minus_raw"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
