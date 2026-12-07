"""Recompute the published confusion matrices and check hydraulic notation."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def confusion_metrics(tn, fp, fn, tp):
    normal, fault = tn + fp, tp + fn
    scores = {"accuracy": ratio(tn + tp, normal + fault)}
    classes = {
        "precision": (ratio(tn, tn + fn), ratio(tp, tp + fp)),
        "recall": (ratio(tn, normal), ratio(tp, fault)),
        "f1": (ratio(2 * tn, 2 * tn + fp + fn), ratio(2 * tp, 2 * tp + fp + fn)),
    }
    for metric, (normal_value, fault_value) in classes.items():
        scores[f"normal_{metric}"] = normal_value
        scores[f"fault_{metric}"] = fault_value
        scores[f"macro_{metric}"] = (normal_value + fault_value) / 2
        scores[f"weighted_{metric}"] = ratio(normal * normal_value + fault * fault_value, normal + fault)
        scores[f"micro_{metric}"] = scores["accuracy"]
    scores.update(
        specificity=ratio(tn, normal),
        npv=ratio(tn, tn + fn),
        false_positive_rate=ratio(fp, normal),
        false_discovery_rate=ratio(fp, fp + tp),
        false_negative_rate=ratio(fn, fault),
        balanced_accuracy=scores["macro_recall"],
        majority_accuracy=ratio(max(normal, fault), normal + fault),
        mcc=ratio(tp * tn - fp * fn, math.sqrt((tp + fp) * fault * normal * (tn + fn))),
    )
    return scores


def wilson(successes, trials, z=1.959963984540054):
    fraction = successes / trials
    den = 1 + z**2 / trials
    center = (fraction + z**2 / (2 * trials)) / den
    radius = z * math.sqrt(fraction * (1 - fraction) / trials + z**2 / (4 * trials**2)) / den
    return [max(0.0, center - radius), min(1.0, center + radius)]


def equation_checks(source):
    # A finite counterexample distinguishes probability units from seconds.
    ref, obs = [20, 22, 24], [23, 25, 27]
    support = sorted(set(ref + obs))
    cdf_residuals = [abs(sum(v <= x for v in ref) - sum(v <= x for v in obs)) / len(ref) for x in support]
    quantile_residuals = [abs(a - b) for a, b in zip(ref, obs)]
    threshold = source["hydraulic"]["threshold"]
    states = source["hydraulic"]["figure_3_states"]
    both_brakes = [state for state, (_, parking, service) in enumerate(states) if parking and service]
    candidates = {
        model: math.prod(len(spec["options"]) for spec in params.values())
        for model, params in source["table_3_grid"].items()
    }
    return {
        "evidence_category": "PAPER_RECOMPUTED",
        "literal_cdf": {"proof": "For all x, both CDF values are in [0,1], hence absolute differences and their fractiles are in [0,1].", "bound": 1, "threshold": threshold, "can_exceed_threshold": 1 > threshold, "example_max_difference": max(cdf_residuals)},
        "quantile_function": {"reference_seconds": ref, "observed_seconds": obs, "example_q90_seconds": quantile_residuals[0], "can_exceed_threshold": quantile_residuals[0] > threshold},
        "figure_3_state_ids_match_binary_mapping": all(i == 4 * s + 2 * p + b for i, (s, p, b) in enumerate(states)),
        "figure_3_both_brakes_engaged": both_brakes,
        "prose_states_claimed_both_engaged": [1, 5],
        "five_incident_disjoint_validation_folds_possible": source["inverter"]["training_incidents"] >= 5,
        "grid_candidates": candidates,
        "grid_five_fold_fits_excluding_refit": sum(candidates.values()) * 5,
    }


def reconcile(source, metrics):
    hydraulic_published = source["hydraulic"]["published_metrics"]
    for name, value in hydraulic_published.items():
        lookup = f"fault_{name}" if name in {"precision", "recall"} else name
        recomputed = metrics["hydraulic"][lookup]
        explanations = {"accuracy": "standard accuracy", "precision": "published value agrees with binary recall", "recall": "published value agrees with binary precision", "specificity": "published value agrees with negative predictive value"}
        yield {"case": "hydraulic", "model": "distribution score", "metric": name, "published": value, "binary": recomputed, "published_minus_binary": value - recomputed, "interpretation": explanations[name]}
    for model, values in source["inverter"]["table_4_metrics"].items():
        for name, value in values.items():
            row = {"case": "inverter", "model": model, "metric": name, "published": value}
            if name == "accuracy":
                accuracy = metrics[model][name]
                row.update(binary=accuracy, macro=accuracy, weighted=accuracy, micro=accuracy, published_minus_binary=value - accuracy, interpretation="matches accuracy at four decimal places")
            else:
                estimates = {
                    scheme: metrics[model][f"{prefix}_{name}"]
                    for scheme, prefix in {"binary": "fault", "macro": "macro", "weighted": "weighted", "micro": "micro"}.items()
                }
                errors = {scheme: value - estimate for scheme, estimate in estimates.items()}
                best = min(errors, key=lambda scheme: abs(errors[scheme]))
                macro_rounded = abs(errors["macro"]) <= 0.0005
                interpretation = "macro matches to three decimals" if macro_rounded else "macro is approximate; ordinary three-decimal rounding cannot explain the difference"
                row.update(estimates, published_minus_binary=errors["binary"], published_minus_macro=errors["macro"], nearest_averaging=best, interpretation=interpretation)
            yield row


def run(root: Path):
    audit_dir = root / "research" / "audit"
    source = json.loads((audit_dir / "source_values.json").read_text(encoding="utf-8"))
    pdf = root / source["paper_file"]
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    if digest != source["paper_sha256"]:
        raise ValueError(f"Unexpected source PDF SHA-256: {digest}")
    matrices = {"hydraulic": source["hydraulic"]["table_1_counts"], **source["inverter"]["figure_8_counts"]}
    metrics = {model: confusion_metrics(*counts) for model, counts in matrices.items()}
    if sum(matrices["hydraulic"]) != 499 or any(sum(counts) != 5192 for model, counts in matrices.items() if model != "hydraulic"):
        raise ValueError("Counts disagree with reported evaluation sample sizes")
    if any([counts[0] + counts[1], counts[2] + counts[3]] != [3947, 1245] for model, counts in matrices.items() if model != "hydraulic"):
        raise ValueError("Figure 8 class supports disagree")
    rows = list(reconcile(source, metrics))
    if not all(round(metrics[model]["accuracy"], 4) == values["accuracy"] for model, values in source["inverter"]["table_4_metrics"].items()):
        raise ValueError("Inverter accuracy reconciliation failed")
    with (audit_dir / "metric_reconciliation.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    tn, fp, fn, tp = matrices["hydraulic"]
    results = {
        "evidence_category": "PAPER_RECOMPUTED",
        "pdf_sha256": digest,
        "confusion_order": ["TN", "FP", "FN", "TP"],
        "confusion_matrices": matrices,
        "metrics": metrics,
        "hydraulic_wilson_95_descriptive": {
            "precision": wilson(tp, tp + fp),
            "recall": wilson(tp, tp + fn),
            "specificity": wilson(tn, tn + fp),
            "accuracy": wilson(tn + tp, tn + fp + fn + tp),
            "caveat": "Illustrative binomial intervals conditional on independent representative observations; reviewed timestamps do not establish those assumptions.",
        },
    }
    for filename, payload in {"equation_checks.json": equation_checks(source), "computed_metrics.json": results}.items():
        (audit_dir / filename).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Verified PDF SHA-256, {len(metrics)} confusion matrices and {len(rows)} metric reconciliations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()
