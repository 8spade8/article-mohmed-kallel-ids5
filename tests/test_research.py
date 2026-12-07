import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.audit_verifier import confusion_metrics
from src.experiments import at_risk
from src.features import (
    fit_healthy_reference, prospective_labels, select_feature_sets, thermal_features,
)
from src.hydraulic import distribution_distances
from src.metrics import alert_starts, classification, event_metrics
from src.simulation import INVERTERS, prospective_thermal, hydraulic_episode
from src import zenodo

ROOT = Path(__file__).resolve().parents[1]


class MathTests(unittest.TestCase):
    def test_published_counts(self):
        values = confusion_metrics(453, 40, 1, 5)
        self.assertAlmostEqual(values["fault_precision"], 5 / 45)
        self.assertAlmostEqual(values["fault_recall"], 5 / 6)

    def test_hydraulic_score_units(self):
        stats = distribution_distances([10, 11, 12], [50, 51, 52])
        self.assertLessEqual(stats["cdf_fixed_1_5"], 1)
        self.assertAlmostEqual(stats["quantile90"], 40)
        self.assertAlmostEqual(stats["wasserstein"], 40)

    def test_binary_metrics(self):
        values = classification([0, 0, 1, 1], [0.1, 0.7, 0.3, 0.9], [0, 1, 0, 1])
        self.assertEqual([values[key] for key in ("tn", "fp", "fn", "tp")], [1] * 4)
        self.assertAlmostEqual(values["average_precision"], (1 + 2 / 3) / 2)

    def test_undefined_precision_is_missing(self):
        values = classification([0, 1], [0.1, 0.2], [0, 0])
        self.assertIsNone(values["precision"])
        self.assertEqual(values["recall"], 0)

    def test_bounded_distance_is_not_a_probability(self):
        scores = [0.1, 0.9]
        self.assertIsNone(classification([0, 1], scores, [0, 1], probability=False)["brier"])
        self.assertAlmostEqual(classification([0, 1], scores, [0, 1])["brier"], 0.01)


class TemporalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = prospective_thermal(42, 3)
        cls.parts = thermal_features(cls.frame)
        cls.training = cls.frame.partition.eq("train")
        cls.reference = fit_healthy_reference(cls.frame, cls.parts[-1], cls.parts[0], cls.training)

    def test_deterministic_generator(self):
        pd.testing.assert_frame_equal(self.frame, prospective_thermal(42, 3))

    def test_distinct_held_out_groups_and_times(self):
        train = self.frame.loc[self.training]
        test = self.frame.loc[self.frame.partition.eq("test")]
        self.assertFalse(set(train.machine_id) & set(test.machine_id))
        self.assertFalse(set(train.episode_id) & set(test.episode_id))
        self.assertLess(train.timestamp.max(), test.timestamp.min())

    def test_prospective_label_boundaries(self):
        labels, eligible = prospective_labels(self.frame, 20, 12)
        positive = self.frame.loc[eligible & labels.eq(1)]
        self.assertTrue((positive.fault_onset - positive.timestamp).between(1, 20).all())
        self.assertTrue(self.frame.loc[eligible, "elapsed_minute"].ge(12).all())
        self.assertTrue(self.frame.loc[eligible, "current_fault_label"].eq(0).all())

    def test_future_perturbation_cannot_change_previous_features(self):
        data = self.frame.copy()
        episode = data.episode_id.iloc[0]
        group = data.episode_id.eq(episode)
        past = group & data.elapsed_minute.le(50)
        future = group & ~past
        data.loc[future, INVERTERS] += 250
        baseline = select_feature_sets(self.frame, self.parts, self.reference)["residual"]
        modified = select_feature_sets(data, thermal_features(data), self.reference)["residual"]
        pd.testing.assert_frame_equal(baseline.loc[past], modified.loc[past])

    def test_test_values_do_not_change_reference_fit(self):
        data = self.frame.copy()
        data.loc[data.partition.eq("test"), INVERTERS] += 250
        new = thermal_features(data)
        reference = fit_healthy_reference(data, new[-1], new[0], self.training)
        np.testing.assert_allclose(reference[INVERTERS[0]][-1].coef_, self.reference[INVERTERS[0]][-1].coef_)

    def test_production_feature_names_exclude_metadata(self):
        sets = select_feature_sets(self.frame, self.parts, self.reference)
        forbidden = {"machine_id", "incident_id", "episode_id", "timestamp", "fault_onset",
                     "precursor_onset", "severity", "partition", "current_fault_label"}
        for name in ("raw", "combined", "residual"):
            self.assertFalse(set(sets[name]) & forbidden)

    def test_hydraulic_sampling_and_finite_state(self):
        frame = hydraulic_episode(42, 0, 2)
        self.assertEqual(len(frame), 1200)
        np.testing.assert_allclose(np.diff(frame.timestamp), 0.1)
        self.assertTrue(frame.PM2.dropna().between(140, 200).all())


class AlertTests(unittest.TestCase):
    def test_replay_retains_healthy_tail_and_stops_an_event_at_onset(self):
        healthy = pd.DataFrame({"episode_id": "H", "timestamp": range(40), "fault_onset": -1,
                                "elapsed_minute": range(40), "score": [0.1] * 38 + [0.9] * 2, "valid": True})
        labelled = prospective_labels(healthy, 10, 12)[1]
        self.assertFalse(labelled.iloc[-1])
        replay = healthy.loc[at_risk(healthy, 12)]
        self.assertEqual(replay.timestamp.tolist(), list(range(12, 40)))
        outcomes, incidents = event_metrics(replay, 0.5, "T3", horizon=10, persistence=2)
        self.assertAlmostEqual(outcomes["observed_hours"], 28 / 60)
        self.assertEqual(outcomes["false_alerts"], 1)
        self.assertEqual(float(incidents[0]["alert_starts"]), 39)
        fault = healthy.assign(fault_onset=22)
        self.assertEqual(fault.loc[at_risk(fault, 12), "timestamp"].tolist(), list(range(12, 22)))

    def test_gap_requires_an_explicit_invalid_sample(self):
        data = pd.DataFrame({"episode_id": "A", "timestamp": [4, 5, 7], "fault_onset": 9,
                             "valid": True, "score": [0.9, 0.2, 0.8]})
        with self.assertRaisesRegex(ValueError, "regular"):
            event_metrics(data, 0.5, "T3")

    def test_nonfinite_score_interrupts_alert(self):
        starts, duration = alert_starts([0.9, 0.9, np.nan, 0.9], 0.6, persistence=2)
        self.assertEqual(starts.tolist(), [1])
        self.assertEqual(duration, 1)

    def test_persistence_and_bad_data_reset(self):
        starts, duration = alert_starts([0.8, 0.8, 0.9, 0.8, 0.9], 0.6, persistence=2,
                                        valid=[True, False, True, True, True])
        self.assertEqual(starts.tolist(), [3])
        self.assertEqual(duration, 2)

    def test_one_alert_credit_per_incident(self):
        data = pd.DataFrame({"episode_id": "A", "timestamp": [4, 5, 6, 7, 8], "fault_onset": 9,
                             "valid": True, "score": [0.9, 0.2, 0.8, 0.1, 0.7]})
        metrics, _ = event_metrics(data, 0.5, "T3", horizon=5)
        self.assertEqual(metrics["alerted_events"], 1)
        self.assertEqual(metrics["false_alerts"], 2)
        self.assertEqual(metrics["median_lead_minutes"], 5)


class ZenodoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.provenance = zenodo.acquire(ROOT / "data/raw/zenodo_17491864", allow_download=False)
        cls.frame = zenodo.load(ROOT / "data/raw/zenodo_17491864")
        cls.unique = zenodo.deduplicate(cls.frame)

    def test_pinned_digest_and_size(self):
        self.assertEqual(self.provenance["sha256"], zenodo.ZENODO_FILE_SHA256)
        self.assertEqual(self.provenance["bytes"], zenodo.ZENODO_FILE_BYTES)
        self.assertEqual(self.provenance["md5"], zenodo.ZENODO_FILE_MD5)
        self.assertEqual(self.provenance["file_count"], 1)

    def test_schema_matches_the_paper(self):
        self.assertTrue(set(zenodo.PAPER_FEATURES) <= set(self.frame.columns))
        self.assertEqual(len(zenodo.PAPER_FEATURES), 21)
        self.assertNotIn("H3InverterTemperature", self.frame.columns)
        self.assertNotIn("timestamp", self.frame.columns)

    def test_counts_and_duplicates(self):
        self.assertEqual(len(self.frame), 25475)
        self.assertEqual(int((self.frame[zenodo.LABEL] == 1).sum()), 7602)
        self.assertEqual(len(self.unique), 2733)
        self.assertEqual(int(self.frame.duplicated(subset=zenodo.PAPER_FEATURES + [zenodo.LABEL]).sum()), 22742)

    def test_labels_are_one_faulty_then_one_normal_block(self):
        for _, group in self.frame.groupby(zenodo.INCIDENT):
            labels = group[zenodo.LABEL].to_numpy()
            changes = np.flatnonzero(labels[1:] != labels[:-1])
            self.assertEqual(len(changes), 1)
            self.assertEqual(labels[0], 1)
            self.assertEqual(labels[-1], 0)

    def test_outputs_carry_the_real_data_tag(self):
        self.assertEqual(zenodo.EVIDENCE, "REAL_ZENODO")
        audit = zenodo.audit(self.frame, self.provenance, self.unique)
        self.assertEqual(audit["evidence_category"], zenodo.EVIDENCE)
        self.assertEqual(audit["rows"]["total"], len(self.frame))

    def test_mixed_radix_error_codes_canonicalise(self):
        self.assertEqual(zenodo.canonical_error("0x1106"), 4358)
        self.assertEqual(zenodo.canonical_error("45056"), 45056)
        self.assertEqual(zenodo.canonical_error(45056), 45056)

    def test_feature_sets_exclude_identifiers_and_label(self):
        train = self.frame[zenodo.INCIDENT] <= 4
        residual, _ = zenodo.expected_temperature(self.frame, train, 12)
        sets = zenodo.feature_sets(self.frame, residual)
        forbidden = {"Incident", "Failure/No Failure", "source_row", "position"}
        for name, values in sets.items():
            self.assertFalse(set(values.columns) & forbidden, name)
            if "position_fraction" in values.columns:
                self.assertTrue(name.startswith("position"), name)
        for name in ("raw", "combined_no_residual", "causal_residual", "residual_plus_raw"):
            self.assertFalse(set(sets[name]) & set(zenodo.ERROR_SLOTS), name)

    def test_future_archive_rows_do_not_change_prefix_residuals(self):
        original = self.unique
        train = original[zenodo.INCIDENT].le(4)
        baseline, reference = zenodo.expected_temperature(original, train, 12)
        incident = original[zenodo.INCIDENT].eq(5)
        boundary = original.loc[incident, "position"].median()
        future = incident & original.position.gt(boundary)
        prefix = incident & ~future
        changed = original.copy()
        changed.loc[future, zenodo.INVERTERS + zenodo.LOADS + ["AmbientTemperature"]] += 500
        changed.loc[future, zenodo.LABEL] = 1 - changed.loc[future, zenodo.LABEL]
        features, altered_reference = zenodo.expected_temperature(changed, train, 12)
        np.testing.assert_allclose(features.loc[prefix], baseline.loc[prefix], equal_nan=True)
        np.testing.assert_allclose(altered_reference["expected"].loc[prefix], reference["expected"].loc[prefix])
        self.assertFalse(features.loc[future].equals(baseline.loc[future]))

    def test_incident_bootstrap_uses_first_minus_second(self):
        labels = [0, 1, 0, 1]
        result = zenodo.cluster_bootstrap(labels, [0, 1, 0, 1], [1, 0, 1, 0],
                                          [1, 1, 2, 2], 20, 42)
        self.assertEqual(result["observed"], 0.5)
        self.assertEqual(result["ci95"], [0.5, 0.5])

    def test_expected_temperature_ignores_test_rows(self):
        train = self.frame[zenodo.INCIDENT] <= 4
        _, baseline = zenodo.expected_temperature(self.frame, train, 12)
        changed = self.frame.copy()
        changed.loc[~train, zenodo.INVERTERS] += 500
        _, perturbed = zenodo.expected_temperature(changed, train, 12)
        for column in zenodo.INVERTERS:
            np.testing.assert_allclose(baseline["models"][column][-1].coef_,
                                       perturbed["models"][column][-1].coef_)

    def test_loio_residual_features_are_refit_per_fold(self):
        train = self.frame[zenodo.INCIDENT] <= 4
        residual, _ = zenodo.expected_temperature(self.frame, train, 12)
        sets = zenodo.feature_sets(self.frame, residual)
        first = self.frame[zenodo.INCIDENT].ne(1)
        second = self.frame[zenodo.INCIDENT].ne(2)
        raw_first = zenodo.fold_feature_set(self.frame, sets, "raw", first, 12)
        raw_second = zenodo.fold_feature_set(self.frame, sets, "raw", second, 12)
        self.assertTrue(raw_first.equals(raw_second))
        residual_first = zenodo.fold_feature_set(self.frame, sets, "causal_residual", first, 12)
        residual_second = zenodo.fold_feature_set(self.frame, sets, "causal_residual", second, 12)
        self.assertFalse(residual_first.equals(residual_second))

    def test_position_control_is_a_label_leak(self):
        from sklearn.linear_model import LogisticRegression
        values = self.unique[["position_fraction"]].to_numpy()
        labels = self.unique[zenodo.LABEL].to_numpy()
        model = LogisticRegression().fit(values, labels)
        score = model.predict_proba(values)[:, 1]
        self.assertGreater(zenodo.metrics(labels, score, 0.5)["average_precision"], 0.9)


if __name__ == "__main__":
    unittest.main()
