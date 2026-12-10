"""Read-only Fashion-MNIST artifact verification; never fit, unpickle or simulate."""

from copy import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from src import artifacts
from src.ablations import DEFAULTS, SWEEPS
from src.checkpoint_storage import _read_checkpoint
from src.data.dataset import ImageDataset
from src.evaluation.metrics import classification_metrics, compare_to_retraining
from src.unlearning.targets import make_forget_target


def inside(root, relative):
    relative = str(relative)
    parts = PurePosixPath(relative)
    if parts.is_absolute() or ".." in parts.parts or "\\" in relative or ":" in relative:
        raise ValueError("Unsafe saved artifact path: " + relative)
    path = (Path(root).resolve() / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Saved artifact leaves the project.")
    return path


def same(actual, expected, label):
    if artifacts.fingerprint(actual) != artifacts.fingerprint(expected):
        raise ValueError("Fashion artifact mismatch: " + label)


def close(actual, expected, label):
    if isinstance(expected, dict):
        for key, value in expected.items():
            close(actual[key], value, label + "/" + key)
    elif isinstance(expected, (str, type(None))):
        same(actual, expected, label)
    else:
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12, err_msg=label)


def array_fingerprint(images, labels, ids):
    """Use the dataset's original dtype-sensitive fingerprint, including signed arrays."""
    import hashlib
    digest = hashlib.sha256()
    for array in (np.asarray(images), np.asarray(labels, dtype=np.int64), np.asarray(ids, dtype=str)):
        digest.update(str((array.shape, array.dtype.str)).encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def verify_optimizer(run, arrays, references=None):
    """Verify the final update, selected weights, Adam/RNG and exact numeric identity."""
    config, identity = run["config"], run["manifest"]["identity"]
    state, _ = _read_checkpoint(run["path"] / "checkpoints/model.resume.json")
    unlearning = references is not None
    training = config["unlearning"]["training"] if unlearning else config["training"]
    metric, seed = ("objective", 8304) if unlearning else ("validation_loss", 6304)
    backend = config["backend"]
    if identity["stage"].startswith("noisy_"):
        backend = {"runtime": backend, "training_noise": identity["training_noise"],
            "expectation_mode": "exact density matrix with exact readout confusion",
            "engine": identity["execution"]["engine"],
            "runtime_fingerprint": identity["execution"]["runtime_fingerprint"]}
    if unlearning:
        initial = references["original_weights"]
        # Per-method run metadata omits the method list from its cache key;
        # the historical optimizer serialized the full UnlearningConfig.
        setting = {"methods": ["guided", "uniform"], **config["unlearning"]}
        problem = {"kind": "unlearning", "seed": seed, "circuit": config["circuit"],
            "backend": backend, "features": arrays["train"], "references": references,
            "config": setting, "method": identity.get("method", "guided")}
    else:
        initial = np.random.default_rng(seed).normal(0., training["initialization_std"], 72)
        problem = {"kind": "supervised", "seed": seed, "circuit": config["circuit"],
            "backend": backend, "train": arrays["train"], "labels": arrays["train_labels"],
            "validation": arrays["validation"], "validation_labels": arrays["validation_labels"]}
    expected = artifacts.fingerprint({"version": 1, "training": training, "metric": metric,
                                      "initial_weights": initial, "problem": problem})
    if (state["identity"] != expected or state["step"] != training["steps"] or state["stopped"]
            or state["selection_metric"] != metric or not 0 <= state["best_step"] <= state["step"]):
        raise ValueError("Optimizer does not match the completed frozen numeric problem: " + str(run["path"]))
    for key in ("weights", "best_weights", "first_moment", "second_moment"):
        if np.asarray(state[key]).shape != (72,) or not np.isfinite(state[key]).all():
            raise ValueError("Invalid final optimizer vector: " + key)
    for key in ("minibatch_rng", "simulator_rng"):
        random = np.random.default_rng()
        random.bit_generator.state = state["streams"][key]
    selected = artifacts.load_arrays(run["path"] / "checkpoints/model.npz")
    np.testing.assert_array_equal(run["weights"]["model"], state["best_weights"])
    np.testing.assert_array_equal(selected["best_weights"], state["best_weights"])
    np.testing.assert_array_equal(selected["last_weights"], state["weights"])
    pd.testing.assert_frame_equal(run["history"].drop(columns="model").sort_index(axis=1),
        pd.DataFrame(state["history"]).sort_index(axis=1), check_dtype=False,
        check_exact=False, atol=1e-12, rtol=1e-12)
    best = run["history"].loc[run["history"].step == state["best_step"], metric]
    if len(best) != 1:
        raise ValueError("Selected checkpoint step is absent from the history.")
    close(best.iloc[0], state["best_score"], "selected score")


class FashionReview:
    """One explicitly selected dataset study, independent of MNIST active defaults."""

    def __init__(self, root, master, *, noisy_index=None, progress=None):
        self.root = Path(root).resolve()
        self.master_path = inside(self.root, master)
        self.state = artifacts.load_json(self.master_path)
        protocol = self.state["protocol"]
        if (protocol.get("dataset") != "fashion_mnist" or protocol.get("source_classes") != [0, 1, 6]
                or protocol.get("forget_definition") != "original" or protocol.get("seed") != 6304):
            raise ValueError("Expected the original-Shirt class-forgetting Fashion-MNIST study.")
        self.protocol = protocol
        for key, expected in {"per_class": 333, "n_folds": 3, "n_features": 6,
                              "supervised_steps": 300, "unlearning_steps": 100}.items():
            same(protocol[key], expected, "registered " + key)
        self.source_fingerprint = self.state["identity"]["source"]
        self.report_path = inside(self.root, self.state["stages"]["primary"])
        self.index = artifacts.load_json(self.report_path)
        if not self.index["complete"]:
            raise ValueError("Primary Fashion results are incomplete; review cannot train missing fits.")
        same(protocol, self.state["identity"]["protocol"], "master protocol")
        same(self.source_fingerprint, self.index["protocol"]["source_fingerprint"], "primary source")
        self.runs, self.arrays, self.conditions, self.split_paths = {}, {}, {}, {}
        self.problems, self.checked_optimizers, self._sources = {}, set(), set()
        self.progress = progress
        self._preloaded = {}
        condition_payloads = {}
        run_links = set()
        for key, link in self.index["conditions"].items():
            condition_payloads[key] = artifacts.load_json(inside(self.root, link["path"]))
            run_links.update(relative for group in ("models", "unlearned")
                             for relative in condition_payloads[key][group].values())
        for stage in ("ablations", "mechanisms"):
            extra = artifacts.load_json(inside(self.root, self.state["stages"][stage]))
            run_links.update(row["run"] for row in extra["records"])
        if noisy_index:
            noisy = artifacts.load_json(inside(self.root, noisy_index))
            run_links.update(row["run"] for group in ("supervised", "unlearned") for row in noisy[group].values())
        # Bounded parallel disk reads/checksums; no simulator or optimizer workers.
        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = {pool.submit(artifacts.load_run, inside(self.root, relative)): relative for relative in run_links}
            for number, future in enumerate(as_completed(pending), 1):
                self._preloaded[inside(self.root, pending[future])] = future.result()
                if self.progress and number % 100 == 0:
                    self.progress(f"Checked artifact hashes for {number}/{len(run_links)} Fashion bundles.")
        for key, link in self.index["conditions"].items():
            path = inside(self.root, link["path"])
            same(artifacts._file_digest(path), link["sha256"], "condition checksum")
            condition = artifacts.load_json(path)
            same(condition["config"], self.index["protocol"]["configs"][key], "condition configuration")
            config = condition["config"]
            same(config["data"]["source_classes"], [0, 1, 6], "model class mapping")
            if config["data"]["dataset"] != "fashion_mnist" or config["unlearning"]["forget_definition"] != "original":
                raise ValueError("Dataset or forget definition differs within Fashion study.")
            same(condition["input_policy"], self.index["protocol"]["input_policy"], "input policy")
            fold = config["data"]["fold"]
            same(condition["split_fingerprint"], self.index["protocol"]["splits"][str(fold)], "fold fingerprint")
            split_path = inside(self.root, condition["split_manifest"])
            split = artifacts.load_json(split_path)
            same(split["fingerprint"], condition["split_fingerprint"], "membership fingerprint")
            self.split_paths[fold] = split_path
            for group in ("models", "unlearned"):
                condition[group] = {role: self.run(relative) for role, relative in condition[group].items()}
            condition["manifest_path"] = path
            self.conditions[key] = condition
            parent, retained = condition["models"]["poisoned"], condition["models"]["retrained_poisoned"]
            arrays, reference_arrays = self.features(parent), self.features(retained)
            np.testing.assert_array_equal(arrays["train_ids"], split["train"]["sample_ids"])
            np.testing.assert_array_equal(arrays["train_original_labels"], split["train"]["labels"])
            forgotten = arrays["train_original_labels"] == 2
            np.testing.assert_array_equal(reference_arrays["train_ids"], arrays["train_ids"][~forgotten])
            if np.any(reference_arrays["train_original_labels"] == 2):
                raise ValueError("A true Shirt entered matched retained-data retraining.")
            for run in (*condition["models"].values(), *condition["unlearned"].values()):
                np.testing.assert_array_equal(run["predictions"]["test_sample_ids"], split["test"]["sample_ids"])
                np.testing.assert_array_equal(run["predictions"]["test_labels"], split["test"]["labels"])
            for method in ("guided", "uniform"):
                self.unlearning(condition["unlearned"]["poisoned_" + method], parent, retained)
            self.conditions[key] = condition
        unique = self.unique()
        for key, condition in unique.conditions.items():
            self.problems[key] = condition
        self.ablation_index = inside(self.root, self.state["stages"]["ablations"])
        self.mechanism_index = inside(self.root, self.state["stages"]["mechanisms"])
        self.noisy_index = inside(self.root, noisy_index) if noisy_index else None

    def run(self, relative):
        path = inside(self.root, relative)
        if not path.is_relative_to(self.root / "results/runs"):
            raise ValueError("Model path leaves results/runs.")
        if path in self.runs:
            return self.runs[path]
        run = self._preloaded.pop(path) if path in self._preloaded else artifacts.load_run(path)
        identity, config = run["manifest"]["identity"], run["config"]
        same(config, identity["config"], "immutable model configuration")
        same(identity["code_fingerprint"], self.source_fingerprint, "training source")
        if config["seed"] != 6304 or config["data"].get("dataset") != "fashion_mnist":
            raise ValueError("Foreign seed or dataset entered Fashion review.")
        phase = {"supervised_model": "primary", "class_unlearning": "primary",
                 "focused_guided_ablation": "ablations", "teacher_intervention": "mechanisms",
                 "noisy_supervised": "noisy_training", "noisy_unlearning": "noisy_training"}[identity["stage"]]
        pinned = self.state["phase_execution"][phase]
        same(identity["environment"], pinned["environment"], "original phase environment")
        execution = identity.get("fresh_protocol", {}).get("execution", identity.get("execution"))
        same(execution, pinned["execution"], "original phase execution")
        source_hash = run["manifest"]["artifact_sha256"]["source.zip"]
        if source_hash not in self._sources:
            from tools.import_noisy_results import source_digest
            same(source_digest(path / "source.zip"), self.source_fingerprint, "source snapshot")
            self._sources.add(source_hash)
        for estimator, scores in run["metrics"]["models"].items():
            probabilities = run["predictions"][f"{estimator}__test"]
            close(scores, classification_metrics(run["predictions"]["test_labels"], probabilities), "saved scores")
        self.runs[path] = run
        if identity["stage"] in ("supervised_model", "noisy_supervised"):
            verify_optimizer(run, self.features(run))
            self.checked_optimizers.add(path)
        if self.progress and len(self.runs) % 100 == 0:
            self.progress(f"Verified {len(self.runs)} Fashion model bundles.")
        return run

    def features(self, run):
        path = run["path"]
        if path not in self.arrays:
            self.arrays[path] = artifacts.load_arrays(path / "features.npz")
            for part in ("train", "validation", "test"):
                values = self.arrays[path][part]
                if values.ndim != 2 or values.shape[1] != 6 or not np.isfinite(values).all():
                    raise ValueError("Invalid saved six-input feature matrix.")
        return self.arrays[path]

    def unlearning(self, run, parent, retained, *, baseline=None, intervention=None):
        identity = run["manifest"]["identity"]
        same(identity["parent_run"], parent["path"].name, "parent link")
        same(identity["reference_run"], retained["path"].name, "retraining link")
        arrays = self.features(parent)
        refs = artifacts.load_json(run["path"] / "training_references.json")["references"]
        forgotten = np.flatnonzero(arrays["train_original_labels"] == 2)
        np.testing.assert_array_equal(refs["forget_indices"], forgotten)
        np.testing.assert_array_equal(refs["original_weights"], parent["weights"]["model"])
        if np.intersect1d(refs["anchor_indices"], forgotten).size or not np.isin(refs["calibration_indices"], forgotten).all():
            raise ValueError("Invalid calibration/anchor membership.")
        if baseline is not None:
            fixed = artifacts.load_json(baseline["path"] / "training_references.json")["references"]
            replaced = {"clean_target_only": "calibration_probabilities", "clean_anchors_only": "anchor_probabilities"}.get(intervention)
            for name in fixed:
                if name != replaced:
                    same(refs[name], fixed[name], "frozen teacher " + name)
        cached = artifacts.load_arrays(run["path"] / "references.npz")
        for key, id_key in (("forget_indices", "forget_ids"), ("anchor_indices", "anchor_ids"), ("calibration_indices", "calibration_ids")):
            if id_key in cached:
                np.testing.assert_array_equal(cached[id_key], arrays["train_ids"][refs[key]])
            elif key in cached:
                np.testing.assert_array_equal(cached[key], refs[key])
        for key in ("anchor_probabilities", "calibration_probabilities", "original_weights"):
            np.testing.assert_array_equal(cached[key], refs[key])
        settings = run["config"]["unlearning"]
        target = make_forget_target(refs["calibration_probabilities"], 2, settings["beta"], identity.get("method", "guided"))
        close(run["metrics"]["target"], target, "forget target")
        close(cached["target"], target, "cached target")
        close(run["metrics"]["retraining_comparison"], compare_to_retraining(
            run["predictions"]["test_labels"], retained["predictions"]["model__test"], run["predictions"]["model__test"]), "retraining KL")
        if run["path"] not in self.checked_optimizers:
            verify_optimizer(run, arrays, refs)
            self.checked_optimizers.add(run["path"])

    def unique(self):
        from src.study_protocol import unique_condition_view
        view = unique_condition_view(self)
        # Analysis identities carry the two attack families; case directions stay in config.
        return view

    def verify_extensions(self):
        ablations = artifacts.load_json(self.ablation_index)
        if not ablations["complete"]:
            raise ValueError("Expected a completed Fashion OFAT index.")
        same(ablations["protocol"]["original_report"], self.report_path.relative_to(self.root).as_posix(), "OFAT primary")
        same(sorted(ablations["protocol"]["problems"]), sorted(self.problems), "OFAT condition coverage")
        keys = set()
        for record in ablations["records"]:
            key = record["problem"], record["parameter"], record["value"]
            if key in keys:
                raise ValueError("Duplicate Fashion ablation configuration.")
            keys.add(key)
            condition = self.problems[record["problem"]]
            run = self.run(record["run"])
            base = condition["unlearned"]["poisoned_guided"]
            parameter = record["parameter"]
            if parameter in DEFAULTS:
                settings = run["config"]["unlearning"]
                differences = [p for p, default in DEFAULTS.items() if settings[p] != default]
                if differences != [parameter] or settings[parameter] != record["value"]:
                    raise ValueError("Ablation is not the declared single-factor change.")
                same(run["manifest"]["identity"]["teacher_run"], base["path"].name, "OFAT teacher")
                self.unlearning(run, condition["models"]["poisoned"], condition["models"]["retrained_poisoned"], baseline=base)
            else:
                role = "poisoned_guided" if parameter == "baseline" else "poisoned_uniform"
                same(run["path"].name, condition["unlearned"][role]["path"].name, "reused comparison")
        expected = {(p, k, v) for p in self.problems for k, values in SWEEPS.items() for v in values if v != DEFAULTS[k]}
        if not expected.issubset(keys):
            raise ValueError("Completed OFAT sweep is missing requested variants.")
        mechanisms = artifacts.load_json(self.mechanism_index)
        if not mechanisms["complete"]:
            raise ValueError("Expected completed Fashion teacher controls.")
        control_keys = set()
        for record in mechanisms["records"]:
            condition = self.problems[record["problem"]]
            run = self.run(record["run"])
            if record["method"].startswith("clean_"):
                key = record["problem"], record["method"]
                if key in control_keys:
                    raise ValueError("Duplicate teacher control.")
                control_keys.add(key)
                self.unlearning(run, condition["models"]["poisoned"], condition["models"]["retrained_poisoned"],
                    baseline=condition["unlearned"]["poisoned_guided"], intervention=record["method"])
        expected_controls = {(key, method) for key, c in self.problems.items()
            if c["config"]["poison"]["rate"] in self.protocol["mechanism_rates"]
            for method in ("clean_target_only", "clean_anchors_only")}
        same(sorted(control_keys), sorted(expected_controls), "teacher-control coverage")
        self.noisy_runs = {}
        if self.noisy_index is not None:
            noisy = artifacts.load_json(self.noisy_index)
            same(noisy["protocol"]["original_report"], self.report_path.relative_to(self.root).as_posix(), "noisy primary")
            for original_id, record in noisy["supervised"].items():
                run = self.run(record["run"])
                source = next(r for r in self.runs.values() if r["path"].name == original_id)
                same(run["manifest"]["identity"]["historical_artifacts"], source["manifest"]["artifact_sha256"], "noisy parent artifacts")
                same(self.features(run), self.features(source), "noisy frozen features")
                resources = artifacts.load_json(run["path"] / "resources.json")
                runtime = resources["torch_runtime"]
                import hashlib, json
                same(hashlib.sha256(json.dumps(runtime, sort_keys=True).encode()).hexdigest(),
                     noisy["protocol"]["execution"]["runtime_fingerprint"], "noisy runtime")
                self.noisy_runs[original_id] = run
            if noisy["unlearned"] or noisy["evaluations"]:
                raise ValueError("This partial-import path requires a review extension for new noisy unlearning/deployment outputs.")
        return self.coverage()

    def coverage(self):
        stages = [("primary", 246, sum(r["manifest"]["identity"]["stage"] in ("supervised_model", "class_unlearning") for r in self.runs.values())),
                  ("parameter_ablations", 972, sum(r["manifest"]["identity"]["stage"] == "focused_guided_ablation" for r in self.runs.values())),
                  ("teacher_controls", 36, sum(r["manifest"]["identity"]["stage"] == "teacher_intervention" for r in self.runs.values())),
                  ("noisy_supervised_retraining", 84, len(getattr(self, "noisy_runs", {}))),
                  ("noisy_unlearning", 162, 0)]
        return pd.DataFrame([{"dataset": "fashion_mnist", "stage": name, "planned": total,
            "completed": count, "remaining": total-count} for name, total, count in stages])


def load_selected(root, *, progress=None):
    root = Path(root).resolve()
    pointer = root / "results/datasets/fashion_mnist/selection.json"
    selected = artifacts.load_json(pointer)
    for name, expected in selected["files"].items():
        same(artifacts._file_digest(inside(root, name)), expected, "selected index checksum")
    review = FashionReview(root, selected["master"], noisy_index=selected.get("noisy_index"), progress=progress)
    review.verify_extensions()
    return review
