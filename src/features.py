"""Past-only thermal features and explicit model feature allow-lists."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.simulation import FLAGS, INVERTERS, MOTORS, SPEED, THERMAL_FEATURES, TORQUE


def thermal_features(data, window=12):
    columns = THERMAL_FEATURES
    raw = data.loc[:, columns]
    episodes = data.episode_id
    physical = pd.DataFrame(index=data.index)
    temporal = pd.DataFrame(index=data.index)
    temperature = INVERTERS + MOTORS
    ambient = raw.AmbientTemperature
    degrees_above_ambient = raw[temperature].sub(ambient, axis=0)
    for column in temperature:
        physical[f"{column}_above_ambient"] = degrees_above_ambient[column]
    for inverter, motor in zip(INVERTERS, MOTORS):
        physical[f"{inverter}_minus_motor"] = raw[inverter] - raw[motor]
        physical[f"{inverter}_imbalance"] = raw[inverter] - raw[INVERTERS].median(axis=1)
    elapsed = data.timestamp.groupby(episodes, sort=False).diff()
    for column in INVERTERS:
        series = raw[column]
        grouped = series.groupby(episodes, sort=False)
        temporal[f"{column}_rate"] = grouped.diff().div(elapsed.where(elapsed > 0))
        rolling = grouped.rolling(window, min_periods=3)
        temporal[f"{column}_mean"] = rolling.mean().droplevel(0).reindex(data.index)
        temporal[f"{column}_std"] = rolling.std().droplevel(0).reindex(data.index)
    expected = pd.DataFrame({"ambient": ambient}, index=data.index)
    for column in TORQUE + SPEED:
        squared_load = (raw[column] / 100) ** 2
        expected[column] = squared_load
        expected[f"{column}_ewm"] = (squared_load.groupby(episodes, sort=False)
                                    .ewm(span=window, min_periods=3, adjust=False).mean()
                                    .droplevel(0).reindex(data.index))
        temporal[f"{column}_ema"] = expected[f"{column}_ewm"]
    return raw, physical, temporal, expected


def fit_healthy_reference(data, expected, raw, training):
    healthy = data.current_fault_label.eq(0) & (data.precursor_onset.eq(-1) | (data.timestamp < data.precursor_onset))
    eligible = training & healthy & data.elapsed_minute.ge(12)
    models = {}
    # Each sensor gets its own response. Priors are population-level and transfer
    # to machines with no local healthy calibration telemetry.
    for column in INVERTERS:
        observed = eligible & raw[column].notna()
        model = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), Ridge(alpha=10))
        models[column] = model.fit(expected.loc[observed], raw.loc[observed, column])
    return models


def residuals(models, raw, expected):
    return pd.DataFrame({f"{column}_healthy_residual": raw[column] - model.predict(expected)
                         for column, model in models.items()}, index=raw.index)


def select_feature_sets(data, parts, reference, window=12):
    raw, physical, temporal, expected = parts
    residual = residuals(reference, raw, expected)
    recent = (residual.groupby(data.episode_id, sort=False).rolling(window, min_periods=3)
              .mean().droplevel(0).reindex(data.index).add_suffix("_mean"))
    calibrated_raw = raw.drop(columns=FLAGS)
    return {
        "raw": raw,
        "no_flags": calibrated_raw,
        "temperature": raw[INVERTERS + MOTORS + ["AmbientTemperature", "EngineTemperature"]],
        "physics": physical,
        "temporal": temporal,
        "combined": pd.concat([raw, physical, temporal], axis=1),
        "residual": pd.concat([raw, physical, temporal, residual, recent], axis=1),
        "error_flags": raw[FLAGS],
        "single_sensor": raw[INVERTERS[:1]],
        "metadata": data.loc[:, ["timestamp", "elapsed_minute"]].assign(
            machine_code=data.machine_id.str.extract(r"(\d+)", expand=False).astype(float),
            episode_code=data.episode_id.str.extract(r"_E(\d+)", expand=False).astype(float)),
    }


def prospective_labels(data, horizon, warmup):
    remaining = data.fault_onset - data.timestamp
    observed_until = data.timestamp.groupby(data.episode_id, sort=False).transform("max")
    positive = remaining.between(1, horizon)
    known_negative = remaining.gt(horizon) | (data.fault_onset.eq(-1) & (observed_until - data.timestamp >= horizon))
    eligible = data.elapsed_minute.ge(warmup) & (positive | known_negative)
    return positive.astype(int), eligible
