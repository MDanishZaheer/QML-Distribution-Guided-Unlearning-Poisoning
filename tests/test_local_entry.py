"""Local notebook integration and portable review, without research execution."""

from contextlib import redirect_stdout
from pathlib import Path
import io
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

from src import artifacts, updated_workflow as workflow
from src.evaluation.saved_results import protect_review


ROOT = Path(__file__).resolve().parents[1]


class LocalEntryTests(unittest.TestCase):
    def notebook(self):
        return json.loads((ROOT / "main_project.ipynb").read_text(encoding="utf-8"))

    def test_default_entry_uses_saved_results_without_hosted_runtime_paths(self):
        notebook = self.notebook()
        code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertNotIn("google.colab", "\n".join(code))
        self.assertNotIn("/content/", "\n".join(code))
        controls = next(source for source in code if source.startswith("SAVED_RESULTS_ONLY"))
        namespace = {}
        exec(controls, namespace)
        self.assertTrue(namespace["SAVED_RESULTS_ONLY"])
        for key, value in namespace.items():
            if key.startswith(("RUN_", "FORCE_", "DOWNLOAD_")):
                self.assertFalse(value, key)
        self.assertEqual(namespace["CHECKPOINT_SAVE_POLICY"], "model_complete")

    def test_project_path_cell_resolves_a_moved_directory(self):
        cell = next("".join(cell["source"]) for cell in self.notebook()["cells"]
                    if "working_directory = Path.cwd().resolve()" in "".join(cell["source"]))
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as folder, patch.object(sys, "path", list(sys.path)), \
                patch.dict(os.environ), redirect_stdout(io.StringIO()):
            root = Path(folder).resolve()
            (root / "src").mkdir()
            (root / "src/study_protocol.py").write_text("")
            nested = root / "working/subdirectory"
            nested.mkdir(parents=True)
            try:
                os.chdir(nested)
                namespace = {"Path": Path, "os": os, "sys": sys}
                exec(cell, namespace)
                self.assertEqual(namespace["PROJECT_ROOT"], root)
                self.assertEqual(Path.cwd(), root)
            finally:
                os.chdir(previous)

    def test_missing_saved_study_stops_without_creating_replacement_results(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            guard = protect_review()
            try:
                with self.assertRaisesRegex(FileNotFoundError, "saved index is missing"):
                    workflow.open_study(root, saved_only=True)
                self.assertFalse((root / "results").exists())
            finally:
                guard.close()

    def test_current_review_record_preserves_training_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            index = root / "results/updated_studies/example/study.json"
            state = {"identity": {"source": "original-training-source"},
                     "stages": {}, "phase_execution": {}}
            artifacts.save_json(index, state)
            before = index.read_bytes()
            guard = protect_review()
            try:
                with patch.object(artifacts, "environment_info", return_value={"review_machine": "synthetic"}):
                    record = workflow.record_review(root, index, state)
            finally:
                guard.close()
            saved = artifacts.load_json(record)
            self.assertTrue(record.is_relative_to(root / "results/reviews"))
            self.assertEqual(saved["study_training_source"], "original-training-source")
            self.assertEqual(saved["review_environment"], {"review_machine": "synthetic"})
            self.assertFalse(saved["training_performed"])
            self.assertFalse(saved["predictions_generated"])
            self.assertEqual(index.read_bytes(), before)

    def test_partial_sweep_review_preserves_completion_and_rejects_ambiguity(self):
        from types import SimpleNamespace
        from src.ablations import SWEEPS
        from src.study_protocol import StudyProtocol

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            primary = root / "results/fresh_studies/example/study.json"
            problem = SimpleNamespace(key="fold_0_clean", baseline={"path": Path("teacher")})
            study = SimpleNamespace(report_path=primary, source_fingerprint="training-source",
                                    ablation_problems=lambda folds: [problem])
            path = root / "results/ablations/example/study.json"
            record = {"complete": False, "records": [], "protocol": {
                "original_report": primary.relative_to(root).as_posix(),
                "original_source": "training-source", "seed": 6304, "updates": 100,
                "sweeps": SWEEPS, "problems": [problem.key], "teachers": ["teacher"]}}
            artifacts.save_json(path, record)
            before = path.read_bytes()
            state = {"stages": {}, "phase_execution": {}}
            with protect_review():
                selected = workflow.component_study(root, root / "state.json", state,
                    study, StudyProtocol(), run=False, review_partial=True)
                self.assertEqual(selected, path)
                self.assertEqual(path.read_bytes(), before)
                self.assertNotIn("ablations", state["stages"])
                self.assertIsNone(workflow.stage_index(root, state, "ablations"))
                artifacts.save_json(root / "results/ablations/duplicate/study.json", record)
                with self.assertRaisesRegex(ValueError, "Multiple ablation studies"):
                    workflow.component_study(root, root / "state.json", state,
                        study, StudyProtocol(), run=False, review_partial=True)


if __name__ == "__main__":
    unittest.main()
