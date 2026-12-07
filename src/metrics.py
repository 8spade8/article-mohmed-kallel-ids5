"""Point, episode and paired-bootstrap metrics with explicit evaluation units."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, matthews_corrcoef, roc_auc_score


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def classification(y, score, predicted, *, probability=True):
    y, score, predicted = np.asarray(y), np.asarray(score), np.asarray(predicted)
    tn, fp, fn, tp = (int(count) for count in confusion_matrix(y, predicted, labels=[0, 1]).ravel())
    recall, specificity = ratio(tp, tp + fn), ratio(tn, tn + fp)
    return dict(n=len(y), positive=tp + fn, tn=tn, fp=fp, fn=fn, tp=tp,
                accuracy=ratio(tp + tn, len(y)), precision=ratio(tp, tp + fp), recall=recall,
                specificity=specificity, npv=ratio(tn, tn + fn),
                balanced_accuracy=(recall + specificity) / 2 if recall is not None and specificity is not None else None,
                f1=ratio(2 * tp, 2 * tp + fp + fn), f2=ratio(5 * tp, 5 * tp + fp + 4 * fn),
                mcc=float(matthews_corrcoef(y, predicted)) if len(y) else None,
                average_precision=float(average_precision_score(y, score)) if np.unique(y).size == 2 else None,
                roc_auc=float(roc_auc_score(y, score)) if np.unique(y).size == 2 else None,
                brier=float(np.mean((score - y) ** 2)) if probability and len(y) else None)


def choose_threshold(y, score, grid):
    y = np.asarray(y, dtype=bool)
    score = np.asarray(score)
    values = []
    for threshold in sorted(set(grid)):
        positive = score >= threshold
        tp = (positive & y).sum()
        values.append((2 * tp / max(1, positive.sum() + y.sum()), float(threshold)))
    return max(values)[1]


def alert_starts(scores, threshold, persistence=1, hysteresis=1.0, cooldown=0, valid=None):
    """Return alert start indices and total alerted observations. Reset on bad data."""
    starts, count, consecutive, next_allowed = [], 0, 0, 0
    active = False
    valid = np.ones(len(scores), dtype=bool) if valid is None else valid
    for index, (score, observed) in enumerate(zip(scores, valid)):
        observed = observed and np.isfinite(score)
        if active and (not observed or score < threshold * hysteresis):
            active = False
            next_allowed = index + cooldown
        if not active:
            consecutive = consecutive + 1 if observed and score >= threshold and index >= next_allowed else 0
            if consecutive >= persistence:
                active, consecutive = True, 0
                starts.append(index)
        count += int(active)
    return np.asarray(starts, dtype=int), count


def event_metrics(predictions, threshold, task, horizon=20, step=1, **policy):
    events, matched, false, alert_duration = 0, 0, 0, 0
    lead, delay, detail = [], [], []
    for episode, group in predictions.groupby("episode_id", sort=False):
        group = group.sort_values("timestamp")
        onset = group.fault_onset.iloc[0]
        if not np.allclose(np.diff(group.timestamp), step, rtol=0, atol=1e-8):
            raise ValueError(f"Expected a regular {step}-minute replay grid in episode {episode}")
        starts, duration = alert_starts(group.score.to_numpy(), threshold, valid=group.valid.to_numpy(), **policy)
        times = group.timestamp.to_numpy()[starts]
        alert_duration += duration * step
        if task == "T3":
            eligible = onset >= 0 and bool(group.timestamp.between(onset - horizon, onset - 1).any())
            hits = times[(times >= onset - horizon) & (times < onset)] if eligible else []
        else:
            end = group.fault_end.iloc[0]
            eligible = onset >= 0 and bool(group.timestamp.between(onset, end, inclusive="left").any())
            hits = times[(times >= onset) & (times < end)] if eligible else []
        events += int(eligible)
        hit = len(hits) > 0
        matched += int(hit)
        misses = len(times) - int(hit)
        false += misses
        first = float(hits[0]) if hit else None
        if hit:
            if task == "T3":
                lead.append(float(onset - first))
            else:
                delay.append(float(first - onset))
        detail.append(dict(episode_id=episode, onset=float(onset), matched=hit, eligible_event=eligible,
                           first_correct_alert=first, alert_starts=";".join(map(str, times)), false_alerts=misses))
    hours = len(predictions) * step / 60
    return (dict(events=events, alerted_events=matched, missed_events=events - matched, false_alerts=false,
                 observed_hours=hours, false_alerts_per_hour=ratio(false, hours),
                 event_recall=ratio(matched, events), event_precision=ratio(matched, matched + false),
                 event_f1=ratio(2 * matched, matched + false + events), alert_duration_minutes=alert_duration,
                 median_lead_minutes=float(np.median(lead)) if lead else None,
                 warnings_at_most_5_min=sum(value <= 5 for value in lead),
                 median_delay_minutes=float(np.median(delay)) if delay else None), detail)


def group_bootstrap_difference(predictions, repeats, seed):
    """Paired AP difference resampling held-out machines, conditional on a seed."""
    rng = np.random.default_rng(seed)
    groups = [group for _, group in predictions.groupby("machine_id", sort=False)]
    differences = []
    for _ in range(repeats):
        sample = pd.concat([groups[index] for index in rng.integers(len(groups), size=len(groups))])
        if sample.y_true.nunique() < 2:
            continue
        differences.append(float(average_precision_score(sample.y_true, sample.augmented)
                                 - average_precision_score(sample.y_true, sample.raw)))
    return differences
