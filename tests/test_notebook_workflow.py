"""Validate notebook cells and run them only with tiny synthetic fixtures."""

import ast
from contextlib import ExitStack, redirect_stdout
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import matplotlib
matplotlib.use("Agg")

from src import artifacts, updated_workflow as workflow
from src.data.dataset import ImageDataset, make_cv_splits
from src.models.parallel_aer import AerExecution
from src.noise_study import run_noise_study
from src.study_protocol import StudyProtocol


ROOT = Path(__file__).resolve().parents[1]


class NotebookWorkflowTests(unittest.TestCase):
    def test_code_cells_are_short_valid_and_saved_outputs_have_review_provenance(self):
        notebook = json.loads((ROOT / "main_project.ipynb").read_text(encoding="utf-8"))
        executed = False
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                ast.parse(source)
                self.assertLessEqual(len(source.splitlines()), 25)
                self.assertFalse(any(o["output_type"] == "error" for o in cell["outputs"]))
                executed |= cell["execution_count"] is not None
        # Saved-review execution is now explicitly requested; keep its visible
        # outputs and require a separate record showing no research execution.
        if executed:
            review = notebook["metadata"]["qml_saved_review"]
            self.assertTrue(review["saved_results_only"])
            self.assertFalse(review["experimental_training_performed"])
            path = (ROOT / review["execution_record"]).resolve()
            self.assertTrue(path.is_relative_to(ROOT / "results/reviews"))
            record = json.loads(path.read_text(encoding="utf-8"))
            self.assertFalse(record["research_training_executed"])
            self.assertFalse(record["quantum_predictions_generated"])
            self.assertFalse(any(record["flags"].values()))

    @unittest.skipUnless(os.environ.get("QML_TORCH_TEST_PYTHON"), "Requires the existing PyTorch test interpreter.")
    def test_notebook_execution_then_guarded_review_with_synthetic_data(self):
        from tools.torch_noisy_service import TorchExecution, TorchProcess
        notebook = json.loads((ROOT / "main_project.ipynb").read_text(encoding="utf-8"))
        class TinyProtocol(StudyProtocol):
            def base_config(self):
                base = super().base_config()
                return replace(base, classical_baselines=False,
                               circuit=replace(base.circuit, reuploads=1, ansatz_reps=1))
        protocol = TinyProtocol(per_class=30, supervised_steps=1, unlearning_steps=1,
                                requested_percent=(0., 10.), mechanism_rates=(.1,))
        random = np.random.default_rng(6304)
        labels = np.repeat([0, 1, 2], 24)
        data = ImageDataset(random.integers(0, 256, (len(labels), 28, 28), dtype=np.uint8),
                            labels, np.array([f"synthetic_notebook_{i}" for i in range(len(labels))]))
        splits = dict(enumerate(make_cv_splits(data, 3, .2, 6304)))
        execution = AerExecution(device="CPU", workers=3, threads=1, memory_mb=512,
                                 circuit_batch_size=512)
        def worker(**kwargs):
            kwargs.pop("python", None)
            return TorchProcess(python=os.environ["QML_TORCH_TEST_PYTHON"], **kwargs)
        def torch_settings(circuit, process, directory, workers):
            return TorchExecution(device=os.environ.get("QML_TORCH_TEST_DEVICE", "CPU"),
                workers=3, max_models=2, prediction_rows=32, runtime_fingerprint=process.fingerprint)
        def small_noise(*args, **kwargs):
            return run_noise_study(*args, **kwargs, levels=(0., .01), families=("combined",), shots=(None, 64))
        def close_figures(figures, destination):
            import matplotlib.pyplot as plt
            for figure in figures.values():
                plt.close(figure)
        with tempfile.TemporaryDirectory() as folder, ExitStack() as patches:
            root = Path(folder)
            artifacts.save_json(root / "data/development_exclusions.json", {"sample_ids": []})
            patches.enter_context(patch("src.study_protocol.StudyProtocol", return_value=protocol))
            patches.enter_context(patch("src.study_protocol.prepare_new_splits", return_value=splits))
            patches.enter_context(patch("src.execution_setup.select_aer_execution", return_value=execution))
            # Engine parity is independently tested using all 72 gradients.
            patches.enter_context(patch("src.execution_setup.validate_torch_against_aer",
                                       return_value={"passed": True, "cases": []}))
            patches.enter_context(patch("src.execution_setup.select_torch_execution", side_effect=torch_settings))
            patches.enter_context(patch("tools.torch_noisy_service.TorchProcess", side_effect=worker))
            patches.enter_context(patch.object(workflow, "TorchProcess", side_effect=worker))
            patches.enter_context(patch.object(workflow, "run_noise_study", side_effect=small_noise))
            patches.enter_context(patch("IPython.display.display"))
            patches.enter_context(patch("src.updated_workflow.show_and_save_figures", side_effect=close_figures))
            namespace = {"PROJECT_ROOT": root,
                         "os": os, "sys": __import__("sys")}
            try:
                # Skip hardware/path/install cells; execute every actual study/analysis cell.
                with redirect_stdout(io.StringIO()):
                    for review in (False, True):
                        for number, cell in enumerate(notebook["cells"]):
                            if cell["cell_type"] != "code" or number < 8:
                                continue
                            source = "".join(cell["source"])
                            print(f"Synthetic notebook {'review' if review else 'execution'}: cell {number}",
                                  file=__import__("sys").stderr, flush=True)
                            if source.startswith("SAVED_RESULTS_ONLY"):
                                lines = source.splitlines()
                                lines[0] = f"SAVED_RESULTS_ONLY = {review}"
                                source = "\n".join(lines)
                                if not review:
                                    source = source.replace('TORCH_DEVICE = "GPU"',
                                        f'TORCH_DEVICE = "{os.environ.get("QML_TORCH_TEST_DEVICE", "CPU")}"')
                            exec(compile(source, f"notebook_cell_{number}", "exec"), namespace)
                self.assertEqual(len(namespace["study"].runs), 33)
                self.assertTrue(namespace["noisy_results"]["coverage"].completed.all())
                self.assertEqual(set(namespace["state"]["stages"]),
                    {"primary", "ablations", "mechanisms", "noisy_training", "fixed_noise"})
            finally:
                if namespace.get("review_guard"):
                    namespace["review_guard"].close()
                __import__("matplotlib.pyplot", fromlist=["close"]).close("all")


if __name__ == "__main__":
    unittest.main()
