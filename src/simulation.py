"""Parameterized synthetic telemetry. Physical states and model inputs are separate."""

import numpy as np
import pandas as pd

COMPONENTS = ("H1", "H2", "D1", "D2", "D3", "D4")
INVERTERS = [f"{name}InverterTemperature" for name in COMPONENTS]
MOTORS = [f"{name}MotorTemperature" for name in COMPONENTS]
TORQUE = ["Hoist1TorqueReference", "Hoist2TorqueReference"]
SPEED = ["Hoist1SpeedReference", "Hoist2SpeedReference"]
FLAGS = [f"EngineErrorSlot{index}" for index in (1, 3, 5)]
THERMAL_FEATURES = INVERTERS + MOTORS + TORQUE + SPEED + FLAGS + [
    "AmbientTemperature", "EngineTemperature"
]
PRESSURES = ["PM2", "PM7", "PM25", "PM33"]


def thermal_episode(rng, machine, episode, incident, start, length, onset, shift=False):
    """Forward Euler, with one-minute steps and phenomenological heat rates in °C/min."""
    asset = np.random.default_rng(machine + 8000)
    minute = np.arange(length)
    timestamp = start + minute
    ambient = (24 + 6 * np.sin(2 * np.pi * timestamp / 1440 - 1.7)
               + 5 * np.sin(2 * np.pi * timestamp / (1440 * 365))
               + rng.normal(0, 2.5) + 4 * shift)
    ambient += rng.normal(0, 0.15, length)
    duty = np.repeat(rng.choice([0.05, 0.32, 0.72, 0.96], (length + 7) // 8,
                                p=[0.16, 0.24, 0.35, 0.25]), 8)[:length]
    load = np.clip(duty[:, None] + rng.normal(0, 0.13, (length, 6)) + 0.09 * shift, 0, 1)
    speed = np.clip(0.67 * load[:, :2] + rng.normal(0.12, 0.18, (length, 2)), 0, 1)
    motor, inverter = np.empty_like(load), np.empty_like(load)
    motor[0] = ambient[0] + asset.uniform(12, 26, 6)
    inverter[0] = ambient[0] + asset.uniform(11, 22, 6)
    cooling = asset.uniform(0.050, 0.087, 6) * rng.uniform(0.86, 1.14)
    if shift:
        cooling *= 1.12
    heat = asset.uniform(1.3, 2.0, 6) * rng.uniform(0.9, 1.12)

    mechanism = "healthy"
    precursor = -1
    severity = 0.0
    loss = np.zeros((length, 6))
    if onset is not None:
        precursor = onset - int(rng.integers(8, 48))
        mechanism = rng.choice(["blocked_airflow", "weak_fan", "intermittent_fan"])
        if shift:
            mechanism = "cycling_cooling"
        severity = float(rng.uniform(0.20, 0.64))
        channel = rng.choice(6, size=int(rng.integers(1, 4)), replace=False)
        growth = np.clip((minute - precursor) / max(1, onset - precursor), 0, 1)
        if mechanism in {"intermittent_fan", "cycling_cooling"}:
            growth *= np.where((minute // 6) % 2 == 0, 0.35, 1)
        if mechanism == "weak_fan":
            growth = growth ** 2
        loss[:, channel] = severity * growth[:, None]

    disturbances = rng.normal(0, 0.24, (2, length, 6))
    for index in range(1, length):
        command = load[index - 1]
        previous_motor, previous_inverter = motor[index - 1], inverter[index - 1]
        coupling = 0.024 * (previous_motor - previous_inverter)
        motor[index] = (previous_motor + 0.55 + (1.7 + heat) * command ** 2
                        - 0.068 * (previous_motor - ambient[index - 1]) - coupling
                        + disturbances[0, index])
        inverter[index] = (previous_inverter + 0.45 + heat * (0.4 * command + command ** 2)
                           - cooling * (1 - loss[index]) * (previous_inverter - ambient[index - 1])
                           + coupling + disturbances[1, index])

    # Sparse status codes come from operating stress and unrelated faults. They are
    # deliberately neither copies of the fault label nor event-onset markers.
    engine = ambient + 34 + 19 * duty + asset.uniform(-4, 7) + rng.normal(0, 2.4, length)
    hot = np.clip((inverter.max(axis=1) - 50) / 50, 0, 0.6)
    stress = rng.random((length, 3)) < (0.015 + 0.065 * duty[:, None] + 0.085 * hot[:, None])
    codes = stress * rng.integers(1, 4, (length, 3))
    observations = pd.DataFrame(np.column_stack([
        inverter + rng.normal(0, 0.65, inverter.shape), motor + rng.normal(0, 0.7, motor.shape),
        100 * load[:, :2], 100 * speed, codes, ambient, engine,
    ]), columns=THERMAL_FEATURES)
    observations = observations.mask(rng.random(observations.shape) < 0.02)
    observations = observations.assign(
        machine_id=f"M{machine:02d}", incident_id=incident, episode_id=episode,
        timestamp=timestamp, elapsed_minute=minute, regime=np.digitize(duty, [0.2, 0.5, 0.8]),
        fault_onset=start + onset if onset is not None else -1,
        precursor_onset=start + precursor if onset is not None else -1,
        fault_type=mechanism, severity=severity,
        current_fault_label=0 if onset is None else (minute >= onset).astype(int),
    )
    observations["row_id"] = episode + ":" + observations.elapsed_minute.astype(str)
    return observations


def paper_thermal(seed, scale):
    """Six selected cohorts. Full simulated warmup is discarded before T1 modeling."""
    rng = np.random.default_rng(seed + 3_711)
    frames = []
    healthy = [3465] * 4 + [1973, 1974]
    fault = [1587, 1588, 1587, 1588, 622, 623]
    for key, (normal, active) in enumerate(zip(healthy, fault)):
        affected = (2 * key) % 15
        minutes = int(round(active * scale))
        start = 34_000 + 67_000 * key
        cohort = f"P{key:02d}"
        case = thermal_episode(rng, affected, f"{cohort}_fault", cohort, start - 48, minutes + 48, 48)
        frames.append(case.iloc[48:])
        normal_count = int(round(normal * scale))
        machines = [(affected + offset) % 15 for offset in [1, 2, 4, 6]]
        for index, machine in enumerate(machines):
            length = normal_count // len(machines) + int(index < normal_count % len(machines))
            reference = thermal_episode(rng, machine, f"{cohort}_peer{index}", cohort,
                                        start - 48, length + 48, None)
            frames.append(reference.iloc[48:])
    data = pd.concat(frames, ignore_index=True)
    return data.assign(partition=np.select([data.incident_id.eq("P03"), data.incident_id.isin(["P04", "P05"])],
                                           ["validation", "test"], default="train"))


def prospective_thermal(seed, episodes_per_machine, shift=False):
    rng = np.random.default_rng(seed + 12_356)
    frames = []
    for machine in range(15):
        partition = "train" if machine < 8 else "validation" if machine < 10 else "test"
        band = 0 if machine < 8 else 1 if machine < 10 else 2
        fault_indices = rng.choice(episodes_per_machine, episodes_per_machine // 2, replace=False)
        for index in range(episodes_per_machine):
            # Draw the same random stream in both scenarios so metadata/fault times pair.
            episode_seed = int(rng.integers(0, 2**32))
            start = band * 112_000 + index * 7000 + machine * 400 + int(rng.integers(0, 400))
            length = int(rng.integers(145, 205))
            onset = int(rng.integers(66, length - 24)) if index in fault_indices else None
            episode = f"M{machine:02d}_E{index:02d}"
            frames.append(thermal_episode(np.random.default_rng(episode_seed), machine, episode,
                                          episode if onset is not None else "", start, length, onset,
                                          shift=shift and partition == "test").assign(partition=partition))
    return pd.concat(frames, ignore_index=True)


def corrupt_thermal(data, scenario, seed):
    affected = data.partition.eq("test")
    result = data.copy()
    rng = np.random.default_rng(seed + 502)
    columns = INVERTERS + MOTORS + ["AmbientTemperature", "EngineTemperature"]
    if scenario == "noise":
        result.loc[affected, columns] += rng.normal(0, 2.5, (int(affected.sum()), len(columns)))
    elif scenario == "missing":
        values = result.loc[affected, columns]
        result.loc[affected, columns] = values.mask(rng.random(values.shape) < 0.24)
    elif scenario == "dropout":
        block = affected & result.elapsed_minute.mod(80).between(32, 62)
        result.loc[block, INVERTERS[:4]] = np.nan
    elif scenario == "unavailable":
        result.loc[affected, INVERTERS[:3]] = np.nan
    elif scenario == "drift":
        result.loc[affected, INVERTERS[:2]] += np.tile(result.loc[affected, "elapsed_minute"].to_numpy()[:, None], (1, 2)) * 0.045
    elif scenario == "freeze":
        for _, group in result.loc[affected].groupby("episode_id"):
            result.loc[group.index[45:80], INVERTERS[1]] = group.iloc[44][INVERTERS[1]]
    else:
        raise ValueError(f"Unknown sensor scenario {scenario}")
    return result


def hydraulic_episode(seed, index, minutes, dt=0.1):
    """Pressure balance dp/dt = supply - demand - leak. Constants are illustrative."""
    rng = np.random.default_rng(seed * 701 + index)
    size = int(minutes * 60 / dt)
    elapsed = np.arange(size) * dt
    state = np.empty(size, dtype=np.int8)
    start, previous = 0, 0
    # Engagement coding from Figure 3: 4*spreader + 2*parking + service.
    transitions = {0: [2], 2: [0, 3, 6], 3: [2], 6: [2]}
    while start < size:
        stop = min(size, start + int(rng.uniform(145, 495) / dt))
        state[start:stop] = previous
        previous = int(rng.choice(transitions[previous]))
        start = stop
    # Train episodes are nominal. Nonadjacent validation/test episodes can be faulty.
    partition = "train" if index % 5 < 2 else "validation" if index % 5 == 2 else "test"
    fault = (partition == "validation" and index % 2 == 0) or (partition == "test" and index % 3 != 0)
    onset = rng.uniform(0.32, 0.47) * elapsed[-1] if fault else -1
    end = min(onset + rng.uniform(0.25, 0.42) * elapsed[-1], elapsed[-1]) if fault else -1
    active = (elapsed >= onset) & (elapsed < end)
    mechanism = ["internal_leak", "weak_pump", "intermittent_demand"][index % 3] if fault else "healthy"
    magnitude = rng.uniform(0.38, 1.15)
    need = np.select([state == 0, state == 2, state == 3, state == 6], [0.48, 0.93, 1.16, 2.18])
    need = need * rng.uniform(0.84, 1.16) + 0.12 * np.sin(elapsed / 65)
    if mechanism == "internal_leak":
        need += active * magnitude
    elif mechanism == "intermittent_demand":
        need += active * magnitude * (1 + np.sin(elapsed / 8))
    supply = 12 * rng.uniform(0.83, 1.17) - active * (5 if mechanism == "weak_pump" else 0)
    lower = rng.uniform(148, 154)
    upper = lower + rng.uniform(27, 32)
    pressure = np.empty(size)
    pressure[0] = (lower + upper) / 2
    pump = np.zeros(size, dtype=bool)
    process_noise = rng.normal(0, 0.055, size)
    for position in range(1, size):
        previous_pressure = pressure[position - 1]
        pump[position] = (previous_pressure < lower) or (pump[position - 1] and previous_pressure < upper)
        pressure[position] = previous_pressure + dt * (pump[position] * supply[position] - need[position]) + process_noise[position]

    normal_sensor = pressure + rng.normal(0, 0.4, size) + rng.uniform(-1, 1) * elapsed / elapsed[-1]
    sensors = np.column_stack([normal_sensor] + [np.where((state & mask) > 0, 74 + 0.18 * pressure, 4)
                                                + rng.normal(0, 1.1, size) for mask in [4, 1, 2]])
    sensors[rng.random(sensors.shape) < 0.004] = np.nan
    # Irregular nominal acquisition gaps are shared by all pressure channels.
    for gap in rng.integers(size // 8, size - 50, 3):
        sensors[gap:gap + int(rng.integers(8, 42))] = np.nan
    return pd.DataFrame(sensors, columns=PRESSURES).assign(
        timestamp=elapsed, state=state, pump=pump, current_fault_label=active.astype(int),
        fault_onset=onset, fault_end=end, fault_type=mechanism, severity=magnitude if fault else 0,
        machine_id=f"HY{index:02d}", incident_id=f"H{index:02d}" if fault else "",
        episode_id=f"H{index:02d}", partition=partition,
    )
