"""Synthetic checks for the new six-input study; no research runs are executed."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import artifacts
from src.config import BackendConfig, CircuitConfig, TrainingConfig
from src.data.dataset import ImageDataset, make_cv_splits
from src.data.feature_randomization import UnitInputPreprocessor
from src.evaluation.analysis_cache import analysis_tables
from src.execution_setup import validate_torch_against_aer
from src.fresh_study import FreshStudy, condition_configs
from src.mechanism_study import control_references
from src.models.circuits import build_malik_circuit, parameter_groups
from src.models.torch_schedule import schedule
from src.models.vqc import VQC
from src.study_protocol import StudyProtocol, execution_plan, prepare_new_splits, rate_table
from src.training import fit_vqc
from src.unlearning.targets import UnlearningReferences


def synthetic_images(per_class=60):
    rng = np.random.default_rng(6304)
    labels = np.repeat(np.arange(3), per_class)
    return ImageDataset(rng.integers(0, 256, (len(labels), 28, 28), dtype=np.uint8),
                        labels, np.array([f"synthetic_{i}" for i in range(len(labels))]))


class UpdatedStudyTests(unittest.TestCase):
    def test_six_input_circuit_and_exported_schedule(self):
        config = StudyProtocol().base_config().circuit
        circuit = build_malik_circuit(config)
        inputs, weights = parameter_groups(circuit)
        self.assertEqual((circuit.num_qubits, len(inputs), len(weights)), (6, 6, 72))
        self.assertEqual(circuit.count_ops()["cx"], 56)
        operations = schedule(config)
        encoded = {i for operation in operations if operation.get("angle", {}).get("kind") == "input"
                   for i in operation["angle"]["indices"]}
        self.assertEqual(encoded, set(range(6)))

    def test_all_six_input_gradients_against_finite_differences(self):
        rng = np.random.default_rng(6304)
        model = VQC(CircuitConfig(n_features=6), BackendConfig(shots=None, device="CPU", max_parallel_threads=1))
        features = rng.uniform(0, np.pi, (2, 6))
        weights = rng.uniform(-1, 1, 72)
        targets = np.eye(3)[[0, 2]]
        _, actual = model.loss_and_gradient(features, targets, weights)
        finite = []
        for index in range(72):
            difference = np.zeros(72)
            difference[index] = 1e-5
            finite.append((model.loss(features, targets, weights + difference) -
                           model.loss(features, targets, weights - difference)) / 2e-5)
        np.testing.assert_allclose(actual, finite, atol=1e-8, rtol=0)
        with self.assertRaises(ValueError):
            model.predict_proba(features[:, :4], weights)

    def test_six_component_preprocessing_fits_training_only(self):
        split = make_cv_splits(synthetic_images(20), 3, .2, 6304)[0]
        preprocessing = UnitInputPreprocessor(6304, n_components=6).fit(split.train.images, split.train.sample_ids)
        self.assertEqual(preprocessing.transform(split.validation.images).shape[1], 6)
        self.assertEqual(set(preprocessing.fit_sample_ids_), set(split.train.sample_ids))
        self.assertFalse(set(preprocessing.fit_sample_ids_) & set(split.test.sample_ids))

    def test_realized_budget_aliases_and_planned_fits(self):
        labels = np.repeat([0, 1, 2], [178, 177, 177])
        class Training:
            def __init__(self):
                self.labels = labels
            def __len__(self):
                return len(self.labels)
        folds = {i: SimpleNamespace(train=Training()) for i in range(3)}
        rates = rate_table(folds)
        self.assertTrue(rates.loc[rates.requested_percent == .5, "poisoned_count"].eq(0).all())
        self.assertTrue(rates.loc[rates.requested_percent == .5, "canonical_condition"].eq("clean").all())
        plan = execution_plan(folds).groupby("stage").fits.sum().to_dict()
        self.assertEqual(plan, {"noiseless_aer": 285, "noisy_pytorch": 285,
                                "ofat_aer": 972, "mechanism_aer": 36})

    def test_all_rate_ablation_selection_uses_every_unique_parent_and_fold(self):
        protocol = StudyProtocol()
        study = FreshStudy.__new__(FreshStudy)
        study.split_paths = dict.fromkeys(protocol.folds)
        study.conditions = {}
        eligible = {"label_flip": 178, "feature_randomization": 177}
        for (fold, name), config in condition_configs(protocol.base_config(),
                protocol.folds, protocol.rates).items():
            poison = config.poison
            count = int(np.floor(poison.rate * eligible.get(poison.kind, 0)))
            case = "clean" if poison.kind == "none" else "poisoned"
            parent = {"path": Path(f"fold_{fold}/{poison.kind}_{count}")}
            reference = {"path": Path(f"fold_{fold}/retained_" +
                (str(count) if poison.kind == "label_flip" else "clean"))}
            study.conditions[fold, name] = {
                "config": artifacts.json_value(config),
                "models": {case: parent, f"retrained_{case}": reference},
                "unlearned": {f"{case}_{method}": {} for method in ("guided", "uniform")}}

        def frozen_problem(name, fold, config, parent, reference, *args, **kwargs):
            return SimpleNamespace(name=name, fold=fold, parent=parent, retrained=reference)

        with patch("src.fresh_study.problem_from_runs", side_effect=frozen_problem):
            problems = study.ablation_problems()
            controls = study.ablation_problems(protocol.folds, protocol.mechanism_rates)
        identities = {(p.fold, p.parent["path"], p.retrained["path"]) for p in problems}
        self.assertEqual(len(problems), 81)
        self.assertEqual(len(identities), 81)
        self.assertEqual(len(controls), 21)
        for fold in protocol.folds:
            selected = [p for p in problems if p.fold == fold]
            self.assertEqual(len(selected), 27)
            self.assertEqual(sum(p.name == "clean" for p in selected), 1)
            for attack in eligible:
                self.assertEqual(sum(p.name.startswith(attack) for p in selected), 13)
            # These requested points are no longer omitted by the old 1/5/10 subset.
            self.assertTrue({f"{attack}_{rate}pct" for attack in eligible
                             for rate in (2, 3, 6, 7, 8, 9)}.issubset({p.name for p in selected}))

    def test_all_rate_ablation_figures_include_every_condition_in_bounded_pages(self):
        from src.ablations import DEFAULTS, SWEEPS
        from src.evaluation.ablation_analysis import comparison_figures
        import matplotlib.pyplot as plt
        conditions = ["clean", *[f"label_flip_{rate}pct" for rate in range(1, 7)]]
        rows = []
        for condition in conditions:
            settings = [("baseline", 1.), ("uniform", 1.)] + [
                (parameter, value) for parameter, values in SWEEPS.items()
                for value in values if value != DEFAULTS[parameter]]
            for parameter, value in settings:
                rows.append(dict(condition=condition, parameter=parameter, value=value,
                    retained_accuracy=.7, forget_recall=.1, forget_confidence=.2,
                    conditional_kl_mean=.1, target_0=.5, target_1=.5))
        figures = comparison_figures({"summary": pd.DataFrame(rows)})
        try:
            for parameter in SWEEPS:
                pages = [figure for key, figure in figures.items()
                         if key.startswith(f"ablation_{parameter}_page_")]
                self.assertEqual(len(pages), 3)
                self.assertEqual({axis.get_title().splitlines()[0] for figure in pages for axis in figure.axes},
                                 {name.replace("_", " ") for name in conditions})
                self.assertTrue(all(len(figure.axes) <= 12 for figure in pages))
            self.assertLessEqual(len(figures["ablation_beta_targets"].axes), 9)
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_partial_ablation_does_not_plot_unexecuted_parameters(self):
        from src.evaluation.ablation_analysis import comparison_figures
        import matplotlib.pyplot as plt
        rows = [dict(condition="clean", parameter=parameter, value=value,
                     retained_accuracy=.7, forget_recall=.1, forget_confidence=.2,
                     conditional_kl_mean=.1, target_0=.5, target_1=.5)
                for parameter, value in (("baseline", 1.), ("uniform", 1.), ("alpha", 0.))]
        figures = comparison_figures({"summary": pd.DataFrame(rows)})
        try:
            self.assertEqual(set(figures), {"ablation_alpha"})
            self.assertIn("Available folds", figures["ablation_alpha"].axes[0].get_title())
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_new_memberships_exclude_development_and_restore_exact_ids(self):
        data = synthetic_images(50)
        excluded = data.sample_ids[np.arange(0, len(data), 5)]
        protocol = StudyProtocol(per_class=30)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            artifacts.save_json(root / "data/development_exclusions.json", {"sample_ids": excluded})
            with patch("src.study_protocol.load_mnist", return_value=(data, None)):
                first = prepare_new_splits(root, protocol)
                with patch("src.study_protocol.make_cv_splits", side_effect=AssertionError("must restore")):
                    restored = prepare_new_splits(root, protocol)
            for index, split in first.items():
                self.assertEqual(split.fingerprint(), restored[index].fingerprint())
                for name in ("train", "validation", "test"):
                    self.assertFalse(set(getattr(split, name).sample_ids) & set(excluded))

    def test_teacher_controls_change_only_the_requested_component(self):
        refs = UnlearningReferences(np.array([2, 3]), np.array([0, 1]), np.array([2]),
            np.array([[.6, .3, .1], [.2, .7, .1]]), np.array([[.4, .3, .3]]), np.ones(72))
        clean_q = np.array([[.2, .7, .1]])
        clean_anchors = np.array([[.7, .2, .1], [.1, .8, .1]])
        target_only = control_references(refs, clean_q, clean_anchors, "clean_target_only")
        anchor_only = control_references(refs, clean_q, clean_anchors, "clean_anchors_only")
        np.testing.assert_array_equal(target_only.anchor_probabilities, refs.anchor_probabilities)
        np.testing.assert_array_equal(anchor_only.calibration_probabilities, refs.calibration_probabilities)
        for field in ("original_weights", "forget_indices", "anchor_indices", "calibration_indices"):
            np.testing.assert_array_equal(getattr(target_only, field), getattr(refs, field))
            np.testing.assert_array_equal(getattr(anchor_only, field), getattr(refs, field))

    def test_full_adam_rng_resume_for_six_inputs(self):
        rng = np.random.default_rng(6304)
        features, labels = rng.uniform(0, np.pi, (12, 6)), np.tile(np.arange(3), 4)
        config = TrainingConfig(steps=3, batch_size=2, evaluate_every=1)
        def model():
            return VQC(CircuitConfig(n_features=6), BackendConfig(shots=None, device="CPU", max_parallel_threads=1))
        full = fit_vqc(model(), features, labels, features[:6], labels[:6], config)
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "resume.json"
            def stop(row):
                if row["step"] == 1:
                    raise InterruptedError("synthetic interruption")
            with self.assertRaises(InterruptedError):
                fit_vqc(model(), features, labels, features[:6], labels[:6], config,
                         callback=stop, checkpoint_path=checkpoint)
            resumed = fit_vqc(model(), features, labels, features[:6], labels[:6], config,
                               checkpoint_path=checkpoint)
        np.testing.assert_allclose(full.last_weights, resumed.last_weights, atol=1e-12, rtol=0)

    def test_analysis_reuse_never_reloads_prediction_arrays(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            index = root / "study.json"
            artifacts.save_json(index, {"complete": True})
            first = analysis_tables(index, root / "tables", lambda: {"summary": pd.DataFrame({"score": [.1, .2]})})
            second = analysis_tables(index, root / "tables", lambda: self.fail("must reuse numeric CSV"))
            pd.testing.assert_frame_equal(first["summary"], second["summary"])

    def test_new_attempt_resumes_when_force_is_returned_to_false(self):
        from src.updated_workflow import open_study
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            artifacts.save_json(root / "data/development_exclusions.json", {"sample_ids": []})
            first, _ = open_study(root)
            forced, _ = open_study(root, force_new_attempt=True)
            self.assertNotEqual(first, forced)
            resumed, _ = open_study(root)
            self.assertEqual(resumed, forced)
            reviewed, _ = open_study(root, saved_only=True)
            self.assertEqual(reviewed, forced)

    def test_saved_review_blocks_six_input_pca_simulation_and_torch_requests(self):
        from src.evaluation.saved_results import protect_review
        from tools.torch_noisy_service import TorchProcess
        guard = protect_review()
        try:
            with self.assertRaises(RuntimeError):
                UnitInputPreprocessor(6304, 6).fit(np.ones((8, 28, 28)))
            with self.assertRaises(RuntimeError):
                TorchProcess.call(None, {"kind": "hello"})
            model = VQC(CircuitConfig(n_features=6), BackendConfig(shots=None, device="CPU"))
            with self.assertRaises(RuntimeError):
                model.expectations(np.ones((1, 6)), np.zeros(72))
        finally:
            guard.close()

    @unittest.skipUnless(os.environ.get("QML_TORCH_TEST_PYTHON"), "Set the existing Torch interpreter to run engine parity checks.")
    def test_torch_production_service_six_input_parity(self):
        from tools.torch_noisy_service import TorchProcess
        with tempfile.TemporaryDirectory() as folder, TorchProcess(
                python=os.environ["QML_TORCH_TEST_PYTHON"],
                device=os.environ.get("QML_TORCH_TEST_DEVICE", "CPU")) as process:
            result = validate_torch_against_aer(CircuitConfig(n_features=6), process, Path(folder))
            self.assertTrue(result["passed"])
            self.assertEqual(len(result["cases"]), 2)


if __name__ == "__main__":
    unittest.main()
