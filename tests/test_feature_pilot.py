"""Synthetic software checks; these are not MNIST research results."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.dataset import ImageDataset, make_cv_splits
from src.data.feature_randomization import FeaturePoisonConfig, feature_variant, unit_inputs
from src.feature_pilot import (
    PilotConfig, _fit_probe, _load_fit, build_probe, corruption_diagnostics,
    fit_preprocessor, load_pilot, prepare_data, run_pilot, select_candidate,
)


def synthetic_dataset(per_class=36):
    random = np.random.default_rng(6304)
    images = random.integers(0, 256, size=(3 * per_class, 28, 28), dtype=np.uint8)
    labels = np.repeat(np.arange(3), per_class)
    ids = np.array([f"synthetic_{index}" for index in range(len(labels))])
    return ImageDataset(images, labels, ids)


class FeaturePilotTests(unittest.TestCase):
    def test_default_protocol_and_seed_validation(self):
        config = PilotConfig()
        self.assertEqual(config.per_class * 3, 999)
        self.assertEqual(config.n_folds, 3)
        self.assertIn(4, config.components)
        with self.assertRaises(ValueError):
            replace(config, seed=1)

    def test_splits_disjoint_and_preprocessing_training_only(self):
        fold = make_cv_splits(synthetic_dataset(), 3, 0.2, 6304)[0]
        fitted = fit_preprocessor(fold.train, 4)
        self.assertEqual(set(fitted.fit_sample_ids_), set(fold.train.sample_ids))
        self.assertFalse(set(fitted.fit_sample_ids_) & set(fold.validation.sample_ids))
        self.assertFalse(set(fitted.fit_sample_ids_) & set(fold.test.sample_ids))
        before = fitted.pca.components_.copy()
        fitted.transform(fold.validation.images)
        np.testing.assert_array_equal(before, fitted.pca.components_)

    def test_signed_normalization_and_nested_feature_corruption(self):
        data = synthetic_dataset(40)
        first = feature_variant(data, FeaturePoisonConfig(rate=0.05))
        second = feature_variant(data, FeaturePoisonConfig(rate=0.10))
        self.assertTrue(np.all(~first.is_poisoned | second.is_poisoned))
        np.testing.assert_array_equal(first.observed.images[first.is_poisoned],
                                      second.observed.images[first.is_poisoned])
        self.assertLess(second.observed.images.min(), 0)
        np.testing.assert_allclose(np.linalg.norm(unit_inputs(second.observed.images), axis=1), 1)
        np.testing.assert_array_equal(second.observed.labels, data.labels)

    def test_projection_diagnostic_has_valid_energy_bounds(self):
        data = synthetic_dataset(30)
        fitted = fit_preprocessor(data, 4)
        result = corruption_diagnostics(data, fitted, (0.10,), 4, 6304)[0]
        self.assertEqual(result["poisoned_count"], 3)
        self.assertTrue(0 <= result["mean_projected_energy_fraction"] <= 1 + 1e-12)
        self.assertTrue(0 <= result["refitted_subspace_distance"] <= 1 + 1e-12)

    def test_selection_requires_both_probes_and_prefers_existing_four(self):
        summary = pd.DataFrame([
            {"representation": "pca_angles", "n_components": k, "model": model,
             "validation_balanced_accuracy_mean": score}
            for k, scores in ((2, (0.8, 0.8)), (4, (0.91, 0.92)), (8, (0.92, 0.93)))
            for model, score in zip(("logistic", "rbf_svm"), scores)])
        self.assertEqual(select_candidate(summary)["representation_candidate"], 4)
        summary.loc[summary.n_components == 4, "validation_balanced_accuracy_mean"] = 0.85
        self.assertEqual(select_candidate(summary)["representation_candidate"], 8)

    def test_completed_probe_reused_and_corruption_rejected(self):
        random = np.random.default_rng(6304)
        features = random.normal(size=(30, 4))
        labels = np.tile(np.arange(3), 10)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            args = (path, "identity", build_probe("logistic"), features, labels,
                    features, labels, np.arange(30).astype(str), {"fold": 0})
            _, status = _fit_probe(*args)
            self.assertEqual(status, "fitted")
            with patch.object(args[2], "fit", side_effect=AssertionError("must reuse")):
                _, status = _fit_probe(*args)
            self.assertEqual(status, "loaded")
            (path / "model.joblib").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "checksum"):
                _load_fit(path, "identity")

    def test_end_to_end_numeric_review_never_refits_or_unpickles(self):
        data = synthetic_dataset(36)
        config = PilotConfig(per_class=36, components=(2, 4, 6), diagnostic_rates=(0.1,))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "synthetic.npz"
            # If prepare_data ever reads official-test arrays, allow_pickle=False
            # rejects these intentionally invalid object arrays.
            np.savez(archive, x_train=data.images, y_train=data.labels,
                     x_test=np.array([object()], dtype=object))
            with patch("src.feature_pilot.ensure_archive", return_value=archive), \
                    patch("src.feature_pilot.runtime_info", return_value={"fixture": True}):
                result = run_pilot(config, root=root, progress=None)
            self.assertEqual(result["manifest"]["completed_probe_fits"], 24)
            self.assertFalse(result["manifest"]["outer_test_scored"])
            self.assertEqual(result["manifest"]["quantum_models_trained"], 0)
            with patch("src.feature_pilot.fit_preprocessor", side_effect=AssertionError("no fit")), \
                    patch("joblib.load", side_effect=AssertionError("no pickle")), \
                    patch("numpy.load", side_effect=AssertionError("no raw data")):
                saved = load_pilot(root=root, config=config)
            pd.testing.assert_frame_equal(result["summary"], saved["summary"], check_exact=False)
            with self.assertRaisesRegex(ValueError, "settings differ"):
                load_pilot(root=root, config=replace(config, per_class=37))
            summary_path = result["directory"] / "summary.csv"
            summary_path.write_text("altered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_pilot(root=root, config=config)


if __name__ == "__main__":
    unittest.main()
