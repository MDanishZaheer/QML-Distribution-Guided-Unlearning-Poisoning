"""Verify a current-study noisy export, then publish immutable saved artifacts.

Downloaded source is hashed and archived as data, never imported or executed.
The selected study's original identities and completed primary models stay intact.
"""

import argparse
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import artifacts
from src.checkpoint_storage import _read_checkpoint
from src.data.feature_randomization import experiment_config
from src.evaluation.metrics import compare_to_retraining
from src.evaluation.saved_results import protect_review
from src.fresh_study import FreshStudy
from src.study_protocol import StudyProtocol, unique_condition_view
from src.updated_workflow import open_study
from tools.import_ablation_review import safe_relative
from tools.import_complete_ablations import publish_new_files
from tools.import_noisy_results import checked_members, validate_study, _same


def validate_optimizer(run, protocol):
    """Verify final Adam/RNG state against the exact saved numeric problem."""
    path = run["path"]
    state, _ = _read_checkpoint(path / "checkpoints/model.resume.json")
    config = experiment_config(run["config"])
    arrays = artifacts.load_arrays(path / "features.npz")
    backend = {"runtime": config.backend, "training_noise": protocol["training_noise"],
        "expectation_mode": "exact density matrix with exact readout confusion",
        "engine": protocol["execution"]["engine"],
        "runtime_fingerprint": protocol["execution"]["runtime_fingerprint"]}
    if run["manifest"]["identity"]["stage"] == "noisy_supervised":
        training, metric, seed = config.training, "validation_loss", protocol["seed"]
        initial = np.random.default_rng(seed).normal(0., training.initialization_std, 72)
        problem = {"kind": "supervised", "seed": seed, "circuit": config.circuit,
            "backend": backend, "train": arrays["train"], "labels": arrays["train_labels"],
            "validation": arrays["validation"], "validation_labels": arrays["validation_labels"]}
    else:
        training, metric, seed = config.unlearning.training, "objective", protocol["seed"] + 2000
        refs = artifacts.load_json(path / "training_references.json")
        initial = refs["original_weights"]
        problem = {"kind": "unlearning", "seed": seed, "circuit": config.circuit,
            "backend": backend, "features": arrays["train"], "references": refs,
            "config": config.unlearning, "method": run["manifest"]["identity"]["method"]}
    expected = artifacts.fingerprint({"version": 1, "training": training, "metric": metric,
                                       "initial_weights": initial, "problem": problem})
    if (state["identity"] != expected or state["step"] != training.steps or state["stopped"]
            or state["selection_metric"] != metric or not 0 <= state["best_step"] <= state["step"]):
        raise ValueError("Final noisy optimizer identity/budget differs from its frozen problem.")
    for name in ("weights", "best_weights", "first_moment", "second_moment"):
        vector = np.asarray(state[name])
        if vector.shape != (72,) or not np.isfinite(vector).all():
            raise ValueError("Invalid optimizer vector: " + name)
    for name in ("minibatch_rng", "simulator_rng"):
        generator = np.random.default_rng()
        generator.bit_generator.state = state["streams"][name]
    selected = artifacts.load_arrays(path / "checkpoints/model.npz")
    np.testing.assert_array_equal(selected["best_weights"], state["best_weights"])
    np.testing.assert_array_equal(selected["last_weights"], state["weights"])
    history = pd.DataFrame(state["history"])
    pd.testing.assert_frame_equal(run["history"].drop(columns="model").sort_index(axis=1),
        history.sort_index(axis=1), check_dtype=False, check_exact=False, atol=1e-12, rtol=1e-12)
    best = history.loc[history.step == state["best_step"], metric]
    if len(best) != 1:
        raise ValueError("Best noisy checkpoint is absent from its history.")
    np.testing.assert_allclose(best.iloc[0], state["best_score"], atol=1e-12, rtol=1e-12)


def import_export(archive, source_index, *, root=ROOT):
    root, archive = Path(root).resolve(), Path(archive).resolve()
    source_index = safe_relative(source_index)
    if not source_index.startswith("results/noisy_training/") or len(Path(source_index).parts) != 4:
        raise ValueError("Select one original noisy study index.")
    digest = artifacts._file_digest(archive)
    audit_dir = root / f"results/reviews/import_{digest[:16]}"
    with protect_review(), zipfile.ZipFile(archive) as incoming, tempfile.TemporaryDirectory(prefix="qml_noisy_import_") as temp:
        staging = Path(temp).resolve()
        names = set(checked_members(incoming))
        source_bytes = incoming.read("Colab/" + source_index)
        index = json.loads(source_bytes)
        state_path, state = open_study(root, saved_only=True)
        study = FreshStudy(root, root / state["stages"]["primary"], progress=lambda s: print(s, flush=True))
        prefix = str(Path(source_index).parent).replace("\\", "/") + "/"
        run_paths = {safe_relative(v["run"]) for group in ("supervised", "unlearned") for v in index[group].values()}
        for relative in run_paths:
            if len(Path(relative).parts) != 4 or Path(relative).parts[:3] not in (
                    ("results", "runs", "noisy_supervised"), ("results", "runs", "noisy_unlearning")):
                raise ValueError("Noisy model leaves its namespace.")
        payload = {}
        selected = [n for n in names if n.startswith("Colab/" + prefix)
                    or any(n.startswith("Colab/" + p + "/") for p in run_paths)]
        for name in selected:
            relative = safe_relative(name.removeprefix("Colab/"))
            path = staging / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(incoming.read(name))
            payload[relative] = path
        # The full export stores helper code at the root. Preserve precisely the
        # bytes bound to the training runtime as archived source, without executing it.
        runtime = index["service_resources"]["torch_runtime"]
        runtime_hash = hashlib.sha256(json.dumps(runtime, sort_keys=True).encode()).hexdigest()
        for name, expected in runtime["source"].items():
            safe_relative(name)
            content = incoming.read("Colab/" + name)
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError("Archived noisy helper source differs: " + name)
            relative = f"results/noisy_training/runtime_support/torch/{runtime_hash[:16]}/{name}"
            path = staging / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            payload[relative] = path
        report = validate_study(staging, root, original=unique_condition_view(study), folds=StudyProtocol().folds,
                                historical_regime="noiseless_trained")
        for number, relative in enumerate(sorted(run_paths), 1):
            run = artifacts.load_run(staging / relative)
            validate_optimizer(run, index["protocol"])
            identity = run["manifest"]["identity"]
            if identity["stage"] == "noisy_unlearning":
                reference = next(v["run"] for v in index["supervised"].values()
                                 if Path(v["run"]).name == identity["reference_run"])
                ref = artifacts.load_run(staging / reference)
                comparison = compare_to_retraining(run["predictions"]["test_labels"],
                    ref["predictions"]["model__test"], run["predictions"]["model__test"])
                for name, value in comparison.items():
                    actual = run["metrics"]["retraining_comparison"][name]
                    if isinstance(value, str):
                        _same(actual, value, "retraining metric " + name)
                    else:
                        np.testing.assert_allclose(actual, value, atol=1e-12, rtol=1e-12)
            if number % 30 == 0:
                print(f"Verified {number}/{len(run_paths)} noisy Adam/RNG checkpoints.", flush=True)
        # Preserve the incoming master index without replacing the local selection.
        incoming_state_name = state_path.relative_to(root).as_posix()
        state_bytes = incoming.read("Colab/" + incoming_state_name)
        incoming_state = json.loads(state_bytes)
        _same(incoming_state["identity"], state["identity"], "master study identity")
        _same(incoming_state["protocol"], state["protocol"], "master protocol")
        _same(incoming_state["stages"]["noisy_training"], source_index, "master noisy selection")
        _same(incoming_state["phase_execution"]["noisy_training"], {
            "execution": index["protocol"]["execution"], "source": index["protocol"]["code_fingerprint"],
            "environment": index["protocol"]["environment"]}, "master noisy execution")
        relative = f"results/reviews/import_{digest[:16]}/source_indexes/updated_study.json"
        path = staging / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(state_bytes)
        payload[relative] = path
        copied = publish_new_files(root, payload)
        report.update(archive=archive.name, archive_sha256=digest, files=len(payload), copied_files=copied,
            optimizer_checkpoints_verified=len(run_paths), source_index_sha256=hashlib.sha256(source_bytes).hexdigest(),
            active_source_replaced=False, predictions_generated=False, provenance_preserved=True)
        artifacts.save_json(audit_dir / "noisy_import.json", report)
        state["stages"]["noisy_training"] = source_index
        state["phase_execution"]["noisy_training"] = incoming_state["phase_execution"]["noisy_training"]
        artifacts.save_json(state_path, state)
        print(json.dumps({k: report[k] for k in ("study_index", "supervised", "unlearning", "deployment_prediction_files", "copied_files")}), flush=True)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--source-index", required=True)
    args = parser.parse_args()
    import_export(args.archive, args.source_index)
