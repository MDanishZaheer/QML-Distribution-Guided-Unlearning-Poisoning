"""Synthetic durable-checkpoint recovery, including loss of runtime-local files."""

import json
import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

from src import checkpoint_storage as storage
from src.config import BackendConfig, CircuitConfig, TrainingConfig
from src.models.vqc import VQC
from src.training import fit_vqc


class StorageTests(unittest.TestCase):
    def test_colab_requires_drive_before_creating_probe_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(Path, "is_mount", return_value=False), self.assertRaisesRegex(RuntimeError, "mounted"):
                storage.verify_checkpoint_storage(root, require_drive=True)
            self.assertFalse((root / "results").exists())

    def test_storage_probe_is_local_to_selected_path_and_does_not_scan_runs(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(storage, "checkpoint_status",
                side_effect=AssertionError("No global checkpoint scan allowed")):
            result = storage.verify_checkpoint_storage(folder)
            self.assertTrue(result["verified"])
            self.assertIsNone(result["drive_mount_verified"])
            self.assertEqual(result["checkpoint_root"], str(Path(folder).resolve() / "results/runs"))

    def test_background_copy_saves_committed_updates(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            durable = root / "project/results/runs/stage/model/checkpoints/model.resume.json"
            copied = Event()
            publish = storage._publish_checkpoint
            def observed(path, content):
                publish(path, content)
                if Path(path) == durable and json.loads(content)["step"] == 2:
                    copied.set()
            with patch.dict("os.environ", {"QML_RUNTIME_CHECKPOINT_DIR": str(root / "scratch")}), \
                    patch.object(storage, "_publish_checkpoint", side_effect=observed):
                with storage.CheckpointMirror(durable, interval=.02, policy="periodic") as local:
                    storage._atomic_bytes(local, json.dumps({"identity": "synthetic", "step": 2}).encode())
                    self.assertTrue(copied.wait(3), "Automatic checkpoint mirror did not publish.")
                    self.assertEqual(storage._read_checkpoint(durable)[0]["step"], 2)

    def test_corrupt_latest_generation_recovers_verified_previous(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            durable = root / "project/results/runs/stage/model/checkpoints/model.resume.json"
            with patch.dict("os.environ", {"QML_RUNTIME_CHECKPOINT_DIR": str(root / "scratch")}):
                mirror = storage.CheckpointMirror(durable, interval=3600, policy="periodic")
                with mirror as local:
                    storage._atomic_bytes(local, b'{"identity":"synthetic","step":1}')
                    mirror.flush_now()
                    storage._atomic_bytes(local, b'{"identity":"synthetic","step":2}')
                    mirror.flush_now()
                durable.write_text('{"identity":"synthetic","step":99}')  # Receipt no longer matches.
                local.unlink()
                with storage.CheckpointMirror(durable, interval=3600, policy="periodic") as restored:
                    self.assertEqual(json.loads(restored.read_text())["step"], 1)
                    self.assertEqual(storage._read_checkpoint(durable)[0]["step"], 1)

    def test_adam_rng_resume_after_unsynced_runtime_cache_is_lost(self):
        random = np.random.default_rng(6304)
        features = random.uniform(0, np.pi, (12, 6))
        labels = np.tile(np.arange(3), 4)
        settings = TrainingConfig(steps=4, batch_size=2, evaluate_every=1)
        def model():
            return VQC(CircuitConfig(n_features=6), BackendConfig(shots=None, device="CPU", max_parallel_threads=1))
        expected = fit_vqc(model(), features, labels, features[:6], labels[:6], settings)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            durable = root / "project/results/runs/stage/model/checkpoints/model.resume.json"
            with patch.dict("os.environ", {"QML_RUNTIME_CHECKPOINT_DIR": str(root / "scratch")}):
                mirror = storage.CheckpointMirror(durable, interval=3600, policy="periodic")
                with self.assertRaisesRegex(InterruptedError, "Simulated runtime loss"):
                    with mirror as local:
                        def expire(row):
                            if row["step"] == 1:
                                mirror.flush_now()
                            if row["step"] == 2:
                                mirror.stop.set()
                                mirror.thread.join()
                                local.unlink()  # Simulate ephemeral disk loss before the next mirror.
                                raise InterruptedError("Simulated runtime loss")
                        fit_vqc(model(), features, labels, features[:6], labels[:6], settings,
                                 checkpoint_path=local, callback=expire)
                saved, _ = storage._read_checkpoint(durable)
                self.assertEqual(saved["step"], 1)
                self.assertTrue(all(key in saved for key in (
                    "weights", "best_weights", "first_moment", "second_moment", "streams", "history")))
                with storage.CheckpointMirror(durable, interval=3600, policy="periodic") as recovered:
                    actual = fit_vqc(model(), features, labels, features[:6], labels[:6], settings,
                                      checkpoint_path=recovered)
                np.testing.assert_allclose(actual.last_weights, expected.last_weights, atol=1e-12, rtol=0)
                self.assertEqual(storage._read_checkpoint(durable)[0]["step"], 4)

    def test_model_complete_policy_publishes_once_and_starts_no_timer(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            durable = root / "project/results/runs/stage/model/checkpoints/model.resume.json"
            publish = storage._publish_checkpoint
            with patch.dict("os.environ", {"QML_RUNTIME_CHECKPOINT_DIR": str(root / "scratch"),
                                         "QML_CHECKPOINT_POLICY": "model_complete"}), \
                    patch.object(storage.Thread, "start", side_effect=AssertionError("No periodic thread allowed")), \
                    patch.object(storage, "_publish_checkpoint", wraps=publish) as writes:
                mirror = storage.CheckpointMirror(durable)
                with mirror as local:
                    for step in range(4):
                        storage._atomic_bytes(local, json.dumps({"identity": "synthetic", "step": step}).encode())
                        mirror.flush_now()  # Legacy step-0 callbacks cannot upload an unfinished fit.
                        self.assertFalse(durable.exists())
                        self.assertEqual(writes.call_count, 0)
                self.assertEqual(writes.call_count, 1)
                self.assertEqual(storage._read_checkpoint(durable)[0]["step"], 3)

    def test_model_complete_policy_does_not_upload_interrupted_fit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            durable = root / "project/results/runs/stage/model/checkpoints/model.resume.json"
            with patch.dict("os.environ", {"QML_RUNTIME_CHECKPOINT_DIR": str(root / "scratch"),
                                         "QML_CHECKPOINT_POLICY": "model_complete"}):
                with self.assertRaises(InterruptedError):
                    with storage.CheckpointMirror(durable) as local:
                        storage._atomic_bytes(local, b'{"identity":"synthetic","step":1}')
                        raise InterruptedError("Unfinished model")
                self.assertFalse(durable.exists())
                with storage.CheckpointMirror(durable) as retained:
                    self.assertEqual(json.loads(retained.read_text())["step"], 1)
                    self.assertFalse(durable.exists())
                self.assertTrue(durable.exists())

    def test_expired_unfinished_fit_restarts_without_changing_finished_checkpoint(self):
        random = np.random.default_rng(6304)
        features = random.uniform(0, np.pi, (12, 6))
        labels = np.tile(np.arange(3), 4)
        settings = TrainingConfig(steps=3, batch_size=2, evaluate_every=1)
        def model():
            return VQC(CircuitConfig(n_features=6), BackendConfig(shots=None, device="CPU", max_parallel_threads=1))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first = root / "project/results/runs/stage/finished/checkpoints/model.resume.json"
            second = root / "project/results/runs/stage/interrupted/checkpoints/model.resume.json"
            with patch.dict("os.environ", {"QML_RUNTIME_CHECKPOINT_DIR": str(root / "scratch"),
                                         "QML_CHECKPOINT_POLICY": "model_complete"}):
                with storage.CheckpointMirror(first) as local:
                    expected = fit_vqc(model(), features, labels, features[:6], labels[:6], settings,
                                      checkpoint_path=local)
                first_bytes = first.read_bytes()
                with self.assertRaises(InterruptedError):
                    with storage.CheckpointMirror(second) as local:
                        def expire(row):
                            if row["step"] == 1:
                                raise InterruptedError("Session expired during another fit")
                        fit_vqc(model(), features, labels, features[:6], labels[:6], settings,
                                 checkpoint_path=local, callback=expire)
                self.assertFalse(second.exists())
                local.unlink()  # Ephemeral files are gone on the next runtime.
                steps = []
                with storage.CheckpointMirror(second) as restarted:
                    actual = fit_vqc(model(), features, labels, features[:6], labels[:6], settings,
                                     checkpoint_path=restarted, callback=lambda row: steps.append(row["step"]))
                self.assertEqual(steps[0], 0)
                self.assertEqual(first.read_bytes(), first_bytes)
                np.testing.assert_allclose(actual.last_weights, expected.last_weights, atol=1e-12, rtol=0)

    def test_progress_identifies_models_in_both_local_and_durable_paths(self):
        from src import training
        from tools.runtime_progress import training_progress
        def fake_optimizer(*args, callback, **kwargs):
            callback({"step": 1})
        output = io.StringIO()
        with patch.object(training, "optimize", fake_optimizer), redirect_stdout(output), training_progress("synthetic"):
            for path in (Path("scratch/shared_stage/model_one/model.resume.json"),
                         Path("project/results/runs/stage/model_two/checkpoints/model.resume.json")):
                training.optimize(np.zeros(1), None, None, TrainingConfig(steps=1), "objective",
                                  checkpoint_path=path)
        self.assertIn("START model_one", output.getvalue())
        self.assertIn("START model_two", output.getvalue())
        self.assertNotIn("START shared_stage", output.getvalue())


if __name__ == "__main__":
    unittest.main()
