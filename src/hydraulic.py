"""Causal hydraulic peak intervals and train-only comparison references."""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.ensemble import IsolationForest

from src.simulation import PRESSURES, hydraulic_episode


def observed_cycles(frame, config):
    observed = frame[PRESSURES].ffill(limit=4)
    valid = observed.notna().all(axis=1).to_numpy()
    pressure = observed.PM2.rolling(5, min_periods=3).median().to_numpy()
    observed_state = (4 * observed.PM7.gt(45).astype(int) + observed.PM25.gt(45).astype(int)
                      + 2 * observed.PM33.gt(45).astype(int)).to_numpy()
    peaks, _ = find_peaks(pressure, prominence=config["peak_prominence_bar"],
                          distance=round(config["peak_minimum_distance_seconds"] / config["dt_seconds"]))
    cycles = []
    for left, right in zip(peaks[:-1], peaks[1:]):
        states = observed_state[left:right + 1]
        if valid[left:right + 1].mean() >= 0.96 and np.all(states == states[0]):
            cycles.append((int(states[0]), (right - left) * config["dt_seconds"]))
    return cycles, observed_state, valid


def distribution_distances(reference, observed):
    grid = np.linspace(0, 1, 101)
    support = np.linspace(min(min(reference), min(observed)), max(max(reference), max(observed)), 101)
    cdf_reference = np.searchsorted(np.sort(reference), support, side="right") / len(reference)
    cdf_observed = np.searchsorted(np.sort(observed), support, side="right") / len(observed)
    cdf_difference = np.abs(cdf_reference - cdf_observed)
    quantile_difference = np.abs(np.quantile(reference, grid) - np.quantile(observed, grid))
    return {
        "cdf_fixed_1_5": float(np.quantile(cdf_difference, 0.9)),
        "quantile10": float(np.quantile(quantile_difference, 0.1)),
        "quantile90": float(np.quantile(quantile_difference, 0.9)),
        "quantile95": float(np.quantile(quantile_difference, 0.95)),
        "ks_state": float(ks_2samp(reference, observed, method="asymp").statistic),
        "wasserstein": float(wasserstein_distance(reference, observed)),
    }


def hydraulic_windows(episodes, config):
    collected, windows = [], []
    step = round(config["interval_minutes"] * 60 / config["dt_seconds"])
    width = round(config["window_minutes"] * 60 / config["dt_seconds"])
    for frame in episodes:
        if frame.partition.iloc[0] == "train":
            cycles, _, _ = observed_cycles(frame, config)
            collected.extend(cycles)
        for endpoint in range(width, len(frame), step):
            segment = frame.iloc[endpoint - width + 1:endpoint + 1]
            cycles, states, valid = observed_cycles(segment, config)
            dominant = int(np.argmax(np.bincount(states[valid]))) if np.any(valid) else -1
            selected = [duration for state, duration in cycles if state == dominant]
            current = frame.iloc[endpoint]
            windows.append(dict(timestamp=current.timestamp / 60, machine_id=current.machine_id,
                                incident_id=current.incident_id, episode_id=current.episode_id,
                                row_id=f"{current.episode_id}:{endpoint}", y_true=int(current.current_fault_label),
                                fault_onset=current.fault_onset / 60 if current.fault_onset >= 0 else -1,
                                fault_end=current.fault_end / 60 if current.fault_end >= 0 else -1,
                                fault_type=current.fault_type, severity=current.severity, state=dominant,
                                partition=current.partition, cycle_count=len(selected), durations=selected,
                                quality=valid.mean(), pressure_span=segment.PM2.quantile(0.95) - segment.PM2.quantile(0.05)))
    all_cycles = pd.DataFrame(collected, columns=["state", "seconds"])
    references = {int(state): group.seconds.to_numpy() for state, group in all_cycles.groupby("state")}
    train_valid = []
    for row in windows:
        reference = references.get(row["state"], [])
        duration = row["durations"]
        valid = (len(reference) >= config["minimum_reference_cycles"] and len(duration) >= config["minimum_window_cycles"]
                 and row["quality"] >= config["minimum_quality"])
        row["valid"] = valid
        if not valid:
            continue
        row.update(distribution_distances(reference, duration))
        row["ks_pooled"] = float(ks_2samp(all_cycles.seconds, duration, method="asymp").statistic)
        median = np.median(reference)
        mad = np.median(np.abs(reference - median))
        row["median_mad"] = float(abs(np.median(duration) - median) / max(1, 1.4826 * mad))
        row["fixed_cycle_cutoff"] = float(-np.median(duration))
        row["median_period"] = float(np.median(duration))
        if row["partition"] == "train":
            train_valid.append([row["median_period"], row["pressure_span"]])
    data = pd.DataFrame(windows).drop(columns="durations")
    data["ewma"] = data.groupby("episode_id", sort=False).median_mad.transform(lambda series: series.ewm(alpha=0.35).mean())
    forest = IsolationForest(n_estimators=60, random_state=42, n_jobs=1).fit(np.asarray(train_valid))
    valid = data.valid
    data.loc[valid, "isolation_forest"] = -forest.score_samples(data.loc[valid, ["median_period", "pressure_span"]].to_numpy())
    return data, all_cycles


def case(seed, profile, config):
    episodes = [hydraulic_episode(seed, index, profile["hydraulic_minutes"], config["dt_seconds"])
                for index in range(profile["hydraulic_episodes"])]
    windows, references = hydraulic_windows(episodes, config)
    return episodes, windows, references
