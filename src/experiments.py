"""Fit development-only models and retain the predictions for every evaluated run."""
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from src.features import fit_healthy_reference, prospective_labels, select_feature_sets, thermal_features
from src.hydraulic import case
from src.metrics import choose_threshold, classification, event_metrics, group_bootstrap_difference
from src.simulation import FLAGS, corrupt_thermal, paper_thermal, prospective_thermal

ROOT = Path(__file__).resolve().parents[1]
IDENTIFIERS = ["row_id", "machine_id", "incident_id", "episode_id", "timestamp", "fault_onset"]
GRID = np.linspace(0.05, 0.95, 19)


def preprocessing(features):
    continuous = [name for name in features if name not in FLAGS]
    categorical = [name for name in features if name in FLAGS]
    return ColumnTransformer([
        ("continuous", make_pipeline(SimpleImputer(), StandardScaler()), continuous),
        ("flags", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ])


def fit_thermal(features, labels, train, validation, seed, candidates):
    best_score, best = -1, None
    for c in candidates:
        model = make_pipeline(preprocessing(features), LogisticRegression(C=c, max_iter=350, random_state=seed))
        model.fit(features.loc[train], labels.loc[train])
        score = average_precision_score(labels.loc[validation], model.predict_proba(features.loc[validation])[:, 1])
        if score > best_score:
            best_score, best = score, model
    return best


def simulations_hash(data):
    return hashlib.sha256(pd.util.hash_pandas_object(data, index=True).to_numpy().tobytes()).hexdigest()


class Recorder:
    def __init__(self, output, seed, config_hash):
        self.output, self.seed, self.config_hash = output, seed, config_hash
        self.metrics, self.events, self.details = [], [], []
        self.edge, self.importance, self.uncertainty, self.permutations = [], [], [], []

    def score(self, predictions, task, protocol, scenario, model, threshold, dataset_hash,
              contribution=False, train_seconds=None, parameters=None):
        experiment = f"{task}_{protocol}_{scenario}_{model}_{self.seed}"
        path = f"predictions/{experiment}.csv.gz"
        predictions = predictions.assign(experiment_id=experiment,
                                         predicted_label=(predictions.valid & predictions.score.ge(threshold)).astype(int))
        predictions.to_csv(self.output / path, index=False)
        scored = predictions.loc[predictions.valid]
        self.metrics.append(dict(task=task, protocol=protocol, seed=self.seed, scenario=scenario, model=model,
                                 evidence="SYNTHETIC_CONTRIBUTION" if contribution else "SYNTHETIC_BASELINE",
                                 threshold=threshold, experiment_id=experiment, prediction_file=path,
                                 dataset_sha256=dataset_hash, configuration_sha256=self.config_hash,
                                 train_seconds=train_seconds, parameters=json.dumps(parameters or {}, default=str),
                                 total_rows=len(predictions), coverage=len(scored) / len(predictions),
                                 **classification(scored.y_true, scored.score, scored.predicted_label,
                                                  probability=task != "H1")))
        return predictions

    def policy(self, test, task, protocol, scenario, model, policy_name, threshold, replay_file, **config):
        event_task = "T3" if task == "T2" else "H2"
        metrics, incidents = event_metrics(test, threshold, event_task, **config)
        metadata = dict(task=task, event_task=event_task, protocol=protocol, scenario=scenario, model=model,
                        seed=self.seed, policy=policy_name, threshold=threshold, replay_file=replay_file,
                        policy_parameters=json.dumps(config, sort_keys=True))
        self.events.append(dict(**metadata, **metrics))
        self.details.extend(dict(**metadata, **record) for record in incidents)


def predictor_rows(data, labels, mask, scores):
    rows = data.loc[mask, IDENTIFIERS].assign(y_true=labels.loc[mask], score=scores, valid=True)
    return rows.reset_index(drop=True)


def at_risk(data, warmup):
    """Score scheduled samples through administrative closure or the first fault onset."""
    pre_event = data.fault_onset.eq(-1) | data.timestamp.lt(data.fault_onset)
    return data.elapsed_minute.ge(warmup) & pre_event


def t1(profile, rec):
    data = paper_thermal(rec.seed, profile["paper_scale"])
    y = data.current_fault_label
    features = thermal_features(data)[0]
    train, val, test = [data.partition.eq(x) for x in ("train", "validation", "test")]
    kwargs = dict(random_state=rec.seed)
    estimators = {
        "ann": MLPClassifier(hidden_layer_sizes=(128,), batch_size=64, max_iter=20, **kwargs),
        "decision_tree": DecisionTreeClassifier(ccp_alpha=0.001, splitter="random", **kwargs),
        "random_forest": RandomForestClassifier(n_estimators=100, criterion="entropy", max_features=10,
                                                 n_jobs=1, **kwargs),
        "xgboost": xgboost.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.1,
                                          colsample_bytree=0.6, subsample=0.6, n_jobs=1, **kwargs),
        "gaussian_nb": GaussianNB(var_smoothing=1.0),
    }
    digest = simulations_hash(data)
    for name, estimator in estimators.items():
        model = make_pipeline(preprocessing(features), estimator)
        start = time.perf_counter()
        model.fit(features.loc[train], y.loc[train])
        elapsed = time.perf_counter() - start
        threshold = choose_threshold(y.loc[val], model.predict_proba(features.loc[val])[:, 1], GRID)
        rows = predictor_rows(data, y, test, model.predict_proba(features.loc[test])[:, 1])
        rec.score(rows, "T1", "paper_incident_test", "nominal", name, threshold, digest,
                  train_seconds=elapsed, parameters=estimator.get_params())
    data[IDENTIFIERS + ["partition", "current_fault_label"]].to_csv(
        rec.output / f"splits_t1_{rec.seed}.csv.gz", index=False)


def combined_threshold(dev, settings):
    costs = settings["costs"]
    events = []
    for threshold in GRID:
        metric, _ = event_metrics(dev, threshold, "T3", horizon=settings["horizon_minutes"],
                                  persistence=settings["alert_persistence"], cooldown=settings["cooldown_minutes"],
                                  hysteresis=settings["hysteresis_ratio"])
        cost = (costs["miss"] * metric["missed_events"] + costs["false_alert"] * metric["false_alerts"]
                + costs["late"] * metric["warnings_at_most_5_min"])
        events.append((cost, -threshold))
    return -min(events)[1]


def t2(profile, settings, rec):
    data = prospective_thermal(rec.seed, profile["episodes_per_machine"])
    digest = simulations_hash(data)
    labels, eligible = prospective_labels(data, settings["horizon_minutes"], settings["warmup_minutes"])
    train, val, test = [data.partition.eq(x) & eligible for x in ("train", "validation", "test")]
    monitor = at_risk(data, settings["warmup_minutes"])
    val_replay, test_replay = [data.partition.eq(x) & monitor for x in ("validation", "test")]
    parts = thermal_features(data, settings["rolling_minutes"])
    reference = fit_healthy_reference(data, parts[-1], parts[0], data.partition.eq("train"))
    features = select_feature_sets(data, parts, reference, settings["rolling_minutes"])
    features["elapsed_only"] = data[["elapsed_minute"]]
    data.assign(y_true=labels, eligible=eligible).to_csv(rec.output / f"telemetry_t2_{rec.seed}.csv.gz", index=False)
    base_models = {}
    test_scores = {}
    selected = ("raw", "residual", "combined", "physics", "temporal", "temperature", "no_flags",
                "error_flags", "single_sensor", "metadata", "elapsed_only")
    for name in selected:
        candidate = features[name]
        start = time.perf_counter()
        model = fit_thermal(candidate, labels, train, val, rec.seed, settings["candidate_c"])
        elapsed = time.perf_counter() - start
        val_scores = model.predict_proba(candidate.loc[val])[:, 1]
        threshold = choose_threshold(labels.loc[val], val_scores, GRID)
        test_scores[name] = model.predict_proba(candidate.loc[test])[:, 1]
        rows = predictor_rows(data, labels, test, test_scores[name])
        rec.score(rows, "T2", "joint", "nominal", f"logistic_{name}", threshold, digest,
                  name in {"residual", "combined", "physics", "temporal"}, elapsed,
                  {"C": model[-1].C, "features": list(candidate.columns)})
        if name in {"raw", "residual"}:
            calibration = LogisticRegression(C=100, max_iter=300).fit(val_scores.reshape(-1, 1), labels.loc[val])
            replay_scores = model.predict_proba(candidate.loc[val_replay])[:, 1]
            dev = predictor_rows(data, labels, val_replay,
                                 calibration.predict_proba(replay_scores.reshape(-1, 1))[:, 1])
            policy_threshold = combined_threshold(dev, settings)
            base_models[name] = model, threshold, calibration, policy_threshold
            latency = []
            sample = candidate.loc[test].iloc[:1]
            for _ in range(40):
                tick = time.perf_counter_ns()
                model.predict_proba(sample)
                latency.append((time.perf_counter_ns() - tick) / 1e6)
            rec.edge.append(dict(seed=rec.seed, model=name, calls=len(latency), median_ms=np.median(latency),
                                 p95_ms=np.quantile(latency, 0.95), scope="one prepared row, preprocessing plus score"))
            for feature, coefficient in zip(model[0].get_feature_names_out(), model[-1].coef_[0]):
                rec.importance.append(dict(seed=rec.seed, model=name, feature=feature, coefficient=coefficient))

    shuffled = labels.copy()
    shuffled.loc[train] = np.random.default_rng(rec.seed).permutation(labels.loc[train])
    model = fit_thermal(features["raw"], shuffled, train, val, rec.seed, [1.0])
    rec.score(predictor_rows(data, labels, test, model.predict_proba(features["raw"].loc[test])[:, 1]),
              "T2", "joint", "nominal", "permuted_train_labels", 0.5, digest)
    rng = np.random.default_rng(np.random.SeedSequence([rec.seed, 1701]))
    repeats = settings["permutation_repeats"] if profile["history"] else 3
    for replicate in range(repeats):
        shuffled.loc[train] = rng.permutation(labels.loc[train])
        null = fit_thermal(features["raw"], shuffled, train, val, rec.seed, settings["candidate_c"])
        values = null.predict_proba(features["raw"].loc[test])[:, 1]
        rows = rec.score(predictor_rows(data, labels, test, values), "T2", "joint", "label_permutation",
                         f"permutation_{replicate:02}", 0.5, digest,
                         parameters={"C": null[-1].C, "replicate": replicate, "permutation_seed_stream": 1701})
        rec.permutations.append(dict(seed=rec.seed, replicate=replicate,
                                     average_precision=average_precision_score(rows.y_true, rows.score)))
    for comparison in ("raw", "combined"):
        compared = data.loc[test, ["machine_id"]].assign(y_true=labels.loc[test], raw=test_scores[comparison],
                                                          augmented=test_scores["residual"])
        boot = group_bootstrap_difference(compared, profile["bootstrap_repeats"], rec.seed)
        rec.uncertainty.extend(dict(seed=rec.seed, comparison=comparison, replicate=i, delta_ap=value)
                               for i, value in enumerate(boot))

    persistence = settings["alert_persistence"]
    cooldown = settings["cooldown_minutes"]
    hysteresis = settings["hysteresis_ratio"]
    policies = {"crossing": {}, "persistence": {"persistence": persistence},
                "hysteresis": {"hysteresis": hysteresis}, "cooldown": {"cooldown": cooldown},
                "combined": {"persistence": persistence, "cooldown": cooldown, "hysteresis": hysteresis}}
    for scenario in ["nominal", "noise", "missing", "dropout", "unavailable", "drift", "freeze", "physical_shift"]:
        modified = data
        values = features
        if scenario != "nominal":
            modified = (prospective_thermal(rec.seed, profile["episodes_per_machine"], shift=True)
                        if scenario == "physical_shift" else corrupt_thermal(data, scenario, rec.seed))
            if not modified[IDENTIFIERS].equals(data[IDENTIFIERS]):
                raise ValueError(f"Test observations are unpaired in {scenario}")
            values = select_feature_sets(modified, thermal_features(modified, settings["rolling_minutes"]),
                                         reference, settings["rolling_minutes"])
        digest_scenario = digest if scenario == "nominal" else simulations_hash(modified)
        for name, (model, threshold, calibration, policy_threshold) in base_models.items():
            scores = test_scores[name] if scenario == "nominal" else model.predict_proba(values[name].loc[test])[:, 1]
            rows = predictor_rows(modified, labels, test, scores)
            if scenario != "nominal":
                rec.score(rows, "T2", "joint", scenario, f"logistic_{name}", threshold, digest_scenario, name == "residual")
            replay_scores = model.predict_proba(values[name].loc[test_replay])[:, 1]
            calibrated = predictor_rows(modified, labels, test_replay,
                                        calibration.predict_proba(replay_scores.reshape(-1, 1))[:, 1])
            calibrated.drop(columns="y_true", inplace=True)
            replay_file = f"replays/T3_{scenario}_{name}_{rec.seed}.csv.gz"
            calibrated.to_csv(rec.output / replay_file, index=False)
            for policy, args in policies.items():
                rec.policy(calibrated, "T2", "joint", scenario, f"logistic_{name}", policy, policy_threshold,
                           replay_file, horizon=settings["horizon_minutes"], **args)

    if profile["history"]:
        diagnostics(data, features["raw"], labels, eligible, settings, rec, digest)
        for horizon in settings["sensitivity_horizons_minutes"]:
            changed, available = prospective_labels(data, horizon, settings["warmup_minutes"])
            tr, va, te = [data.partition.eq(p) & available for p in ("train", "validation", "test")]
            for name in ("raw", "residual"):
                model = fit_thermal(features[name], changed, tr, va, rec.seed, settings["candidate_c"])
                cutoff = choose_threshold(changed.loc[va], model.predict_proba(features[name].loc[va])[:, 1], GRID)
                rows = predictor_rows(data, changed, te, model.predict_proba(features[name].loc[te])[:, 1])
                rec.score(rows, "T2", f"horizon_{horizon}", "nominal", f"logistic_{name}", cutoff, digest,
                          name == "residual")


def diagnostics(data, features, labels, eligible, settings, rec, digest):
    rng = np.random.default_rng(rec.seed)
    episode = pd.Series(rng.random(data.episode_id.nunique()), index=data.episode_id.unique())
    machine = data.machine_id.str[1:].astype(int)
    ranks = data.timestamp.rank(pct=True)
    assignments = {
        "diagnostic_random_row": pd.Series(rng.random(len(data)), index=data.index),
        "diagnostic_episode": data.episode_id.map(episode),
        "diagnostic_machine": machine.mod(5) / 5 + 0.05,
        "diagnostic_forward": ranks,
    }
    for name, value in assignments.items():
        tr, va, te = [(value < 0.6) & eligible, value.between(0.6, 0.8, inclusive="left") & eligible,
                      (value >= 0.8) & eligible]
        if labels.loc[tr].nunique() < 2 or labels.loc[va].nunique() < 2 or not te.any():
            continue
        model = fit_thermal(features, labels, tr, va, rec.seed, settings["candidate_c"])
        cutoff = choose_threshold(labels.loc[va], model.predict_proba(features.loc[va])[:, 1], GRID)
        rec.score(predictor_rows(data, labels, te, model.predict_proba(features.loc[te])[:, 1]),
                  "T2", name, "nominal", "logistic_raw", cutoff, digest)


def h1(profile, settings, rec):
    episodes, windows, references = case(rec.seed, profile, settings)
    references.to_csv(rec.output / f"hydraulic_references_{rec.seed}.csv", index=False)
    episodes[0].iloc[::10].to_csv(rec.output / f"hydraulic_example_{rec.seed}.csv.gz", index=False)
    digest = simulations_hash(pd.concat(episodes, ignore_index=True))
    val = windows.loc[windows.partition.eq("validation") & windows.valid]
    test = windows.loc[windows.partition.eq("test")]
    columns = [*IDENTIFIERS, "fault_end", "y_true", "valid", "state", "cycle_count"]
    for name in ("cdf_fixed_1_5", "quantile10", "quantile90", "quantile95", "ks_state", "ks_pooled",
                 "wasserstein", "median_mad", "fixed_cycle_cutoff", "ewma", "isolation_forest"):
        grid = val[name].dropna().quantile(np.linspace(0.05, 0.95, 19)).to_list()
        threshold = 1.5 if name == "cdf_fixed_1_5" else choose_threshold(val.y_true, val[name], grid or [0])
        rows = test[columns].assign(score=test[name].fillna(0.0))
        predictions = rec.score(rows, "H1", "episode", "nominal", name, threshold, digest, name == "ks_state")
        replay_file = f"predictions/{predictions.experiment_id.iloc[0]}.csv.gz"
        for p in (1, settings["alert_persistence"]):
            rec.policy(rows, "H1", "episode", "nominal", name, f"persistence_{p}", threshold,
                       replay_file, step=settings["interval_minutes"], persistence=p)


def run(profile, output, seed=None, force=False):
    output = Path(output)
    config = yaml.safe_load((ROOT / "configs" / f"{profile}.yaml").read_text(encoding="utf-8"))
    evaluation = yaml.safe_load((ROOT / "configs/evaluation.yaml").read_text(encoding="utf-8"))
    if seed is not None:
        config["seeds"] = [seed]
    fingerprint = hashlib.sha256(json.dumps([config, evaluation], sort_keys=True).encode())
    for name in ("simulation.py", "hydraulic.py", "features.py", "metrics.py", "experiments.py"):
        fingerprint.update((Path(__file__).parent / name).read_bytes())
    fingerprint.update(f"{np.__version__}:{pd.__version__}:{sklearn.__version__}:{xgboost.__version__}".encode())
    key = fingerprint.hexdigest()
    summary_path = output / "summary.json"
    if summary_path.is_file():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if previous["configuration_sha256"] == key and not force:
            required = previous.get("output_files", [])
            if required and all((output / name).is_file() for name in required):
                return previous
            raise FileNotFoundError(f"Cached run under {output} is incomplete. Use --force to rebuild it.")
        if not force:
            raise FileExistsError(f"Use another --output or --force for {output}")
        summary_path.unlink()
    output.mkdir(parents=True, exist_ok=True)
    (output / "predictions").mkdir(exist_ok=True)
    (output / "replays").mkdir(exist_ok=True)
    trackers = dict(metrics=[], events=[], details=[], edge=[], importance=[], uncertainty=[], permutations=[])
    started = datetime.now(timezone.utc).isoformat()
    with threadpool_limits(limits=1):
        for s in config["seeds"]:
            rec = Recorder(output, s, key)
            for label, action in [
                ("T1", lambda: t1(config, rec)),
                ("T2", lambda: t2(config, evaluation["thermal"], rec)),
                ("H1/H2", lambda: h1(config, evaluation["hydraulic"], rec)),
            ]:
                tick = time.perf_counter()
                action()
                print(f"{label}, seed {s}: {time.perf_counter() - tick:.2f} s", flush=True)
            for name in trackers:
                trackers[name].extend(getattr(rec, name))
    for name, rows in trackers.items():
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)
    required = ([f"{name}.csv" for name in trackers] + [row["prediction_file"] for row in trackers["metrics"]]
                + sorted({row["replay_file"] for row in trackers["events"]})
                + [f"{prefix}_{s}.{ext}" for s in config["seeds"] for prefix, ext in
                   (("splits_t1", "csv.gz"), ("telemetry_t2", "csv.gz"),
                    ("hydraulic_references", "csv"), ("hydraulic_example", "csv.gz"))])
    summary = {"profile": profile, "configuration_sha256": key, "started_utc": started, "output_files": required,
               "config": config, "evaluation": evaluation, "metrics": len(trackers["metrics"]),
               "event_results": len(trackers["events"]), "python": platform.python_version(),
               "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__,
               "sklearn": sklearn.__version__, "xgboost": xgboost.__version__}
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
