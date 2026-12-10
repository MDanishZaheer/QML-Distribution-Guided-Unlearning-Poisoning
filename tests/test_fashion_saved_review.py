"""Two-dataset saved-review boundaries using fabricated numeric files only."""

import ast
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import artifacts
from src.config import UnlearningConfig, CircuitConfig, BackendConfig
from src.data.dataset import ImageDataset
from src.data.feature_randomization import SignedFeatureDataset
from src.evaluation.fashion_review import array_fingerprint, inside, verify_optimizer
from src.evaluation.saved_results import protect_review
from tools.add_fashion_notebook import add_fashion_cells
from tools.import_fashion_results import publish


class FashionSavedReviewTests(unittest.TestCase):
    def test_import_path_boundaries_and_collision_preflight_preserve_existing_files(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for relative in ("../other", "C:/other", "/other", "results/../../other", "results\\other"):
                with self.assertRaises(ValueError):
                    inside(root, relative)
            source = root / "source"
            source.write_bytes(b"new numeric fixture")
            existing = root / "results/existing"
            existing.parent.mkdir()
            existing.write_bytes(b"immutable original")
            payload = {"data/new": source, "results/existing": source}
            with self.assertRaisesRegex(ValueError, "overwritten"):
                publish(root, payload)
            self.assertFalse((root / "data/new").exists())
            self.assertEqual(existing.read_bytes(), b"immutable original")
            self.assertEqual(publish(root, {"results/new": source}), 1)
            self.assertEqual(publish(root, {"results/new": source}), 0)

    def test_saved_guard_blocks_fashion_download_before_network(self):
        from src.data import fashion_mnist
        guard = protect_review()
        try:
            with TemporaryDirectory() as directory, patch("urllib.request.urlopen", side_effect=AssertionError("network")):
                with self.assertRaisesRegex(RuntimeError, "Saved-results review blocks"):
                    fashion_mnist.download_fashion_mnist(directory)
        finally:
            guard.close()

    def test_original_and_signed_array_fingerprints_preserve_dtype_and_labels(self):
        labels, ids = np.array([0, 2]), np.array(["synthetic_a", "synthetic_b"])
        for dataset in (ImageDataset(np.ones((2, 28, 28), dtype=np.uint8), labels, ids),
                        SignedFeatureDataset(-np.ones((2, 28, 28)), labels, ids)):
            self.assertEqual(array_fingerprint(dataset.images, labels, ids), dataset.fingerprint())
        self.assertNotEqual(array_fingerprint(np.ones((2, 28, 28), dtype=np.uint8), labels, ids),
                            array_fingerprint(np.ones((2, 28, 28), dtype=float), labels, ids))

    def test_optimizer_restores_historical_method_list_without_changing_saved_config(self):
        setting = artifacts.json_value(UnlearningConfig())
        references = {"original_weights": np.zeros(72), "forget_indices": [1], "anchor_indices": [0],
                      "calibration_indices": [1], "anchor_probabilities": [[.6, .3, .1]],
                      "calibration_probabilities": [[.4, .4, .2]]}
        arrays = {"train": np.ones((2, 6))}
        config = {"circuit": artifacts.json_value(CircuitConfig(n_features=6)),
                  "backend": artifacts.json_value(BackendConfig(shots=None)),
                  "unlearning": {k: v for k, v in setting.items() if k != "methods"}}
        before = deepcopy(config)
        problem = {"kind": "unlearning", "seed": 8304, "circuit": config["circuit"],
            "backend": config["backend"], "features": arrays["train"], "references": references,
            "config": setting, "method": "guided"}
        expected = artifacts.fingerprint({"version": 1, "training": setting["training"],
            "metric": "objective", "initial_weights": references["original_weights"], "problem": problem})
        rng = np.random.default_rng(6304).bit_generator.state
        history = pd.DataFrame([{"step": 100, "objective": 1.}])
        state = {"identity": expected, "step": 100, "stopped": False, "selection_metric": "objective",
            "best_step": 100, "best_score": 1., "weights": np.zeros(72), "best_weights": np.zeros(72),
            "first_moment": np.zeros(72), "second_moment": np.zeros(72), "history": history.to_dict("records"),
            "streams": {"minibatch_rng": rng, "simulator_rng": rng}}
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            artifacts.save_arrays(path / "checkpoints/model.npz", best_weights=np.zeros(72), last_weights=np.zeros(72))
            run = {"path": path, "config": config, "manifest": {"identity": {"stage": "class_unlearning", "method": "guided"}},
                   "weights": {"model": np.zeros(72)}, "history": history.assign(model="model")}
            with patch("src.evaluation.fashion_review._read_checkpoint", return_value=(state, b"fixture")):
                verify_optimizer(run, arrays, references)
                state["identity"] = "incorrect"
                with self.assertRaisesRegex(ValueError, "Optimizer"):
                    verify_optimizer(run, arrays, references)
        self.assertEqual(config, before)

    def test_notebook_extension_preserves_mnist_outputs_and_is_idempotent(self):
        original = {"cell_type": "code", "id": "existing-mnist", "source": ["x = 1"],
                    "execution_count": 3, "outputs": [{"output_type": "stream", "text": "MNIST"}]}
        notebook = {"cells": [{"cell_type": "markdown", "source": ["# Original"]}, deepcopy(original)]}
        add_fashion_cells(notebook)
        first = deepcopy(notebook)
        add_fashion_cells(notebook)
        self.assertEqual(notebook, first)
        self.assertEqual(notebook["cells"][1], original)
        for cell in notebook["cells"][2:]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                ast.parse(source)
                self.assertLessEqual(len(source.splitlines()), 25)

    def test_cross_dataset_tables_do_not_pool_same_named_conditions(self):
        from src.evaluation.two_dataset_analysis import comparison_tables
        row = {"seed": 6304, "attack": "label_flip", "poison_rate": .1, "model": "poisoned_guided",
               "metric": "retained_accuracy", "fold_sd": .02, "n_folds": 3, "mean": .9}
        mnist = {"fold_summary": pd.DataFrame([row])}
        fashion = {"fold_summary": pd.DataFrame([{**row, "mean": .7}])}
        tables = comparison_tables(mnist, fashion)
        values = tables["fold_summary"].set_index("dataset")["mean"].to_dict()
        self.assertEqual(values, {"MNIST": .9, "Fashion-MNIST": .7})
        self.assertEqual(tables["protocols"].forget.nunique(), 2)


if __name__ == "__main__":
    unittest.main()
