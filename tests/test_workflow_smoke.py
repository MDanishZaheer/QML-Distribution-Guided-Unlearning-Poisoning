"""Tiny synthetic end-to-end checks across the fresh study's real runners."""

from dataclasses import replace
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import matplotlib
matplotlib.use("Agg")

from src import artifacts
from src.ablations import ablation_execution, run_study
from src.config import BackendConfig
from src.data.dataset import ImageDataset, make_cv_splits
from src.evaluation import fresh_analysis, noisy_training_analysis
from src.evaluation.ablation_analysis import study_tables as ablation_tables
from src.evaluation.noise_analysis import noise_tables
from src.evaluation.response_analysis import response_tables
from src.fresh_study import run_fresh_study
from src.mechanism_study import mechanism_tables, run_mechanism_study
from src.models.noise import NoiseExecution, NoiseSetting
from src.models.parallel_aer import AerExecution
from src.noise_study import load_noise_inputs, run_noise_study
from src.noisy_training import load_training_problems, noisy_training_execution, run_noisy_training
from src.study_protocol import StudyProtocol, unique_condition_view


class WorkflowSmokeTests(unittest.TestCase):
    def test_synthetic_primary_components_noise_and_optional_torch(self):
        random = np.random.default_rng(6304)
        labels = np.repeat([0, 1, 2], 24)
        data = ImageDataset(random.integers(0, 256, (len(labels), 28, 28), dtype=np.uint8),
                            labels, np.array([f"synthetic_{i}" for i in range(len(labels))]))
        splits = dict(enumerate(make_cv_splits(data, 3, .2, 6304)))
        protocol = StudyProtocol(per_class=30, supervised_steps=1, unlearning_steps=1,
                                 requested_percent=(0., 10.), mechanism_rates=(.1,))
        config = replace(protocol.base_config(), classical_baselines=False)
        execution = AerExecution(device="CPU", workers=3, threads=1,
                                 memory_mb=512, circuit_batch_size=512)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            study, index = run_fresh_study(root, splits, execution, base=config,
                rates=(.1,), label="synthetic_software_smoke", progress=None)
            self.assertEqual(len(study.runs), 33)
            with patch("src.fresh_study.stages.fit_vqc", side_effect=AssertionError("Completed fit was retrained")), \
                    patch("src.fresh_study.stages.unlearn", side_effect=AssertionError("Completed unlearning was rerun")):
                repeated, repeated_index = run_fresh_study(root, splits, execution, base=config,
                    rates=(.1,), label="synthetic_software_smoke", progress=None)
            self.assertEqual(index, repeated_index)
            self.assertEqual(set(study.runs), set(repeated.runs))
            tables = fresh_analysis.study_tables(study)
            self.assertFalse(response_tables(tables)["response_summary"].empty)
            self.assertEqual(set(tables["metrics"].fold), {0, 1, 2})
            import matplotlib.pyplot as plt
            from src.evaluation.preparation import prepare_outputs, load_outputs
            prepared, previews = prepare_outputs(splits, protocol, root / "preparation")
            self.assertEqual(len(prepared["memberships"]), 9)
            self.assertEqual(set(previews), {"training_input_changes", "label_flip_10pct_examples",
                                            "feature_randomization_10pct_examples"})
            self.assertEqual(set(load_outputs(root / "preparation")[0]), set(prepared))
            from src.evaluation.response_analysis import response_figures
            figures = {**fresh_analysis.comparison_figures(tables),
                       **fresh_analysis.detailed_figures(study, 0),
                       **response_figures(tables, response_tables(tables))}
            for figure in figures.values():
                figure.canvas.draw()
                plt.close(figure)
            problems = study.ablation_problems((0,), (.1,))
            mechanism = run_mechanism_study(study, problems, execution, progress=None)
            self.assertEqual(len(mechanism_tables(mechanism, root)["summary"]), 8)
            with ablation_execution(root):
                ablation = run_study(study, problems[:1], execution,
                                     baseline_checks=False, progress=None)
            self.assertTrue(ablation_tables(ablation, root)[1]["coverage"].completed.all())
            unique = unique_condition_view(study)
            inputs, bindings = load_noise_inputs(unique, (0,), "all")
            noise = run_noise_study(unique, inputs, bindings,
                NoiseExecution(device="CPU", circuit_batch_size=32, threads=1, memory_mb=512),
                levels=(0., .01), families=("combined",), shots=(None, 64),
                allow_execution=True, progress=None)
            self.assertTrue(noise_tables(noise, root)[1]["coverage"].completed.all())
            if os.environ.get("QML_TORCH_TEST_PYTHON"):
                from tools.torch_noisy_service import TorchExecution, TorchProcess, torch_training_backend
                noisy_problems, old_inputs, old_bindings = load_training_problems(unique, (0,), "all")
                with TorchProcess(python=os.environ["QML_TORCH_TEST_PYTHON"],
                        device=os.environ.get("QML_TORCH_TEST_DEVICE", "CPU")) as process:
                    torch_execution = TorchExecution(
                        device=os.environ.get("QML_TORCH_TEST_DEVICE", "CPU"), workers=3,
                        max_models=2, prediction_rows=32, runtime_fingerprint=process.fingerprint)
                    with torch_training_backend(process), noisy_training_execution(root):
                        noisy = run_noisy_training(unique, noisy_problems, old_inputs, old_bindings,
                            torch_execution, setting=NoiseSetting("combined", .01),
                            allow_training=True, progress=None)
                noisy_index, noisy_tables = noisy_training_analysis.noisy_training_tables(noisy, root)
                self.assertTrue(noisy_index["complete"])
                self.assertTrue(noisy_tables["coverage"].completed.all())
                self.assertEqual(len(noisy_index["supervised"]) + len(noisy_index["unlearned"]), 11)


if __name__ == "__main__":
    unittest.main()
