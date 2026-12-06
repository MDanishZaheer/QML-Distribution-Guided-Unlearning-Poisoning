"""Synthetic multi-session recovery; never use MNIST or research checkpoints."""

from dataclasses import replace
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src import artifacts, experiment_stages as stages, updated_workflow as workflow
from src.ablations import ablation_execution, run_study
from src.data.dataset import ImageDataset, make_cv_splits
from src.fresh_study import run_fresh_study
from src.models.parallel_aer import AerExecution
from src.study_protocol import StudyProtocol


def complete_bundles(root, stage):
    """Small temporary fixture inventory, not the production startup check."""
    bundles = {}
    for manifest in (root / "results/runs" / stage).glob("*/manifest.json"):
        if artifacts.load_json(manifest)["status"] == "complete":
            artifacts.load_run(manifest.parent)  # Verify checksums before recording.
            bundles[manifest.parent.name] = {
                file: (file.read_bytes(), file.stat().st_mtime_ns)
                for file in manifest.parent.rglob("*") if file.is_file()}
    return bundles


class ResumeSafetyTests(unittest.TestCase):
    def test_changed_study_identity_stops_without_new_attempt_or_pointer_write(self):
        for change in ("protocol", "source", "development_exclusions"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                artifacts.save_json(root / "data/development_exclusions.json", {"sample_ids": []})
                path, _ = workflow.open_study(root)
                pointer = root / "results/updated_studies/latest.json"
                before = pointer.read_bytes()
                protocol = StudyProtocol()
                if change == "protocol":
                    protocol = replace(protocol, per_class=334)
                elif change == "source":
                    (root / "requirements.txt").write_text("changed synthetic dependency\n")
                else:
                    artifacts.save_json(root / "data/development_exclusions.json", {"sample_ids": ["different"]})
                with self.assertRaisesRegex(ValueError, "Resume safety check"):
                    workflow.open_study(root, protocol)
                self.assertEqual(pointer.read_bytes(), before)
                self.assertEqual([file.resolve() for file in
                    (root / "results/updated_studies").glob("*/study.json")], [path])

    def test_missing_pointer_to_existing_study_does_not_start_fresh(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            artifacts.save_json(root / "data/development_exclusions.json", {"sample_ids": []})
            path, _ = workflow.open_study(root)
            pointer = root / "results/updated_studies/latest.json"
            pointer.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "latest.json is missing"):
                workflow.open_study(root)
            self.assertFalse(pointer.exists())
            self.assertTrue(path.is_file())

    def test_orphan_model_folder_without_study_metadata_blocks_fresh_start(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            artifacts.save_json(root / "data/development_exclusions.json", {"sample_ids": []})
            (root / "results/runs").mkdir(parents=True)
            with self.assertRaisesRegex(FileNotFoundError, "latest.json is missing"):
                workflow.open_study(root)
            self.assertFalse((root / "results/updated_studies/latest.json").exists())

    def test_startup_status_checks_only_linked_stages_and_pinned_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            index = root / "results/ablations/example/study.json"
            artifacts.save_json(index, {"complete": True})
            environment = {"synthetic_environment": "unchanged"}
            source = artifacts.source_fingerprint()
            state = {"stages": {"ablations": index.relative_to(root).as_posix()},
                     "phase_execution": {"primary": {
                         "source": source, "environment": environment}}}
            with patch.object(Path, "glob", side_effect=AssertionError("No global scans")), \
                    patch.object(artifacts, "source_fingerprint", return_value=source), \
                    patch.object(workflow, "execution_environment", return_value=environment):
                status = workflow.resume_check(root, state, {"primary": True, "ablations": True})
            self.assertEqual(status.set_index("stage").status.to_dict(), {
                "primary": "unfinished", "ablations": "complete", "mechanisms": "not started",
                "noisy_training": "not started", "fixed_noise": "not started"})
            before = artifacts.fingerprint(state)
            with patch.object(workflow, "execution_environment", return_value={"changed": True}), \
                    self.assertRaisesRegex(ValueError, "source/environment changed"):
                workflow.resume_check(root, state, {"primary": True})
            self.assertEqual(artifacts.fingerprint(state), before)

    def test_partial_primary_and_ablation_skip_finished_models_after_runtime_loss(self):
        random = np.random.default_rng(6304)
        labels = np.repeat([0, 1, 2], 24)
        data = ImageDataset(random.integers(0, 256, (72, 28, 28), dtype=np.uint8), labels,
                            np.array([f"synthetic_resume_{i}" for i in range(72)]))
        splits = {0: make_cv_splits(data, 3, .2, 6304)[0]}
        protocol = StudyProtocol(per_class=30, supervised_steps=1, unlearning_steps=1,
                                 requested_percent=(0., 10.), mechanism_rates=(.1,))
        base = protocol.base_config()
        config = replace(base, classical_baselines=False,
                         circuit=replace(base.circuit, reuploads=1, ansatz_reps=1))
        execution = AerExecution(device="CPU", workers=1, threads=1,
                                 memory_mb=512, circuit_batch_size=512)
        def interrupt_after_complete(event):
            if event.get("completed") == 1:
                raise InterruptedError("Synthetic session loss after a completed model")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with tempfile.TemporaryDirectory() as scratch, patch.dict(os.environ, {
                    "QML_RUNTIME_CHECKPOINT_DIR": scratch, "QML_CHECKPOINT_POLICY": "model_complete"}):
                with self.assertRaisesRegex(InterruptedError, "Synthetic session loss"):
                    run_fresh_study(root, splits, execution, base=config, rates=(.1,),
                        label="synthetic_multisession", progress=interrupt_after_complete)
                finished = complete_bundles(root, "fresh_supervised")
                self.assertTrue(finished)
            self.assertFalse(Path(scratch).exists())  # The previous runtime disk is gone.

            original_fit, original_unlearn = stages.fit_vqc, stages.unlearn
            calls = []
            def guard(function):
                def checked(*args, checkpoint_path, **kwargs):
                    name = Path(checkpoint_path).parent.name
                    self.assertNotIn(name, finished, "A completed model was retrained")
                    calls.append(name)
                    return function(*args, checkpoint_path=checkpoint_path, **kwargs)
                return checked
            with tempfile.TemporaryDirectory() as scratch, patch.dict(os.environ, {
                    "QML_RUNTIME_CHECKPOINT_DIR": scratch, "QML_CHECKPOINT_POLICY": "model_complete"}), \
                    patch.object(stages, "fit_vqc", guard(original_fit)), \
                    patch.object(stages, "unlearn", guard(original_unlearn)):
                study, index = run_fresh_study(root, splits, execution, base=config, rates=(.1,),
                                              label="synthetic_multisession", progress=None)
            self.assertTrue(artifacts.load_json(index)["complete"])
            self.assertEqual(len(calls), len(study.runs) - len(finished))
            for files in finished.values():
                for file, (content, modified) in files.items():
                    self.assertEqual((file.read_bytes(), file.stat().st_mtime_ns), (content, modified))

            problems = [problem for problem in study.ablation_problems((0,)) if problem.name == "clean"]
            with tempfile.TemporaryDirectory() as scratch, patch.dict(os.environ, {
                    "QML_RUNTIME_CHECKPOINT_DIR": scratch, "QML_CHECKPOINT_POLICY": "model_complete"}), \
                    ablation_execution(root):
                with self.assertRaisesRegex(InterruptedError, "Synthetic session loss"):
                    run_study(study, problems, execution, baseline_checks=False,
                              progress=interrupt_after_complete)
                finished = complete_bundles(root, "ablations")
                self.assertTrue(finished)
            self.assertFalse(Path(scratch).exists())
            calls.clear()
            from src.unlearning import methods
            original = methods.unlearn
            with tempfile.TemporaryDirectory() as scratch, patch.dict(os.environ, {
                    "QML_RUNTIME_CHECKPOINT_DIR": scratch, "QML_CHECKPOINT_POLICY": "model_complete"}), \
                    ablation_execution(root), patch.object(methods, "unlearn", guard(original)):
                index = run_study(study, problems, execution, baseline_checks=False, progress=None)
            self.assertTrue(artifacts.load_json(index)["complete"])
            self.assertEqual(len(calls), 12 - len(finished))
            for files in finished.values():
                for file, (content, modified) in files.items():
                    self.assertEqual((file.read_bytes(), file.stat().st_mtime_ns), (content, modified))


if __name__ == "__main__":
    unittest.main()
