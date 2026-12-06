"""Read verified numeric exports separately from complete/resumable model bundles."""

from dataclasses import asdict, replace
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import ast
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd

from src import artifacts, ablations
from src.evaluation.ablation_analysis import tables_from_summary
from src.evaluation.metrics import classification_metrics, compare_to_retraining, forgetting_changes
from src.unlearning.targets import make_forget_target


CORE_FILES = ("metrics.json", "predictions.npz", "weights.npz", "history.csv",
              "references.npz", "training_references.json", "resources.json", "source.zip")


def _inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root / "results/ablation_reviews"):
        raise ValueError("Numeric review artifacts must stay in the review namespace.")
    return path


def read_blob(root, entry):
    path = _inside(root, entry["path"])
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != entry["sha256"]:
        raise ValueError("Numeric review artifact checksum mismatch: " + entry["path"])
    return content


def selected_review(root, primary_index, *, full_index=None):
    root = Path(root).resolve()
    pointer = root / "results/ablation_reviews/latest.json"
    if not pointer.exists():
        return None
    entry = artifacts.load_json(pointer)
    path = _inside(root, entry["index"])
    if artifacts._file_digest(path) != entry["sha256"]:
        raise ValueError("The selected numeric review index changed.")
    review = artifacts.load_json(path)
    if (review["primary_index"] != Path(primary_index).resolve().relative_to(root).as_posix()
            or review["primary_sha256"] != artifacts._file_digest(primary_index)
            or review.get("scope") != "verified_numeric_review_only"):
        raise ValueError("The numeric review belongs to a different primary study.")
    if full_index is not None:
        full = artifacts.load_json(full_index)
        if full["protocol"]["original_report"] != review["primary_index"]:
            raise ValueError("Full bundles and numeric exports belong to different studies.")
        keys = {(r["problem"], r["parameter"], r["value"], r["run"]) for r in full["records"]}
        if all((r["problem"], r["parameter"], r["value"], r["run"]) in keys for r in review["records"]):
            return None  # These exact outcomes now have full model bundles.
    return path


def complete_bundle_tables(index_file, root):
    """Review one full-bundle index, preserving partial sweep and device coverage."""
    root = Path(root).resolve()
    index, summary = ablations.load_study(index_file, root)
    devices = {}
    for relative in summary.run.unique():
        path = (root / relative).resolve()
        resources = artifacts.load_json(path / "resources.json")
        devices[relative] = resources.get("actual_device", "unrecorded")
    summary["actual_training_device"] = summary.run.map(devices)
    summary["artifact_scope"] = "complete_model_bundle"
    summary["checkpoint_bundle_verified"] = True
    tables = tables_from_summary(index, summary)
    coverage = tables["coverage"]
    coverage["recorded_complete_in_source"] = coverage.completed
    coverage["checkpoint_bundle_verified"] = coverage.completed
    tables["availability_summary"] = coverage.groupby("parameter", as_index=False).agg(
        planned=("completed", "size"), recorded_complete=("completed", "sum"),
        verified_numeric_results=("completed", "sum"), full_checkpoint_bundles=("completed", "sum"))
    # Replace any exclusions CSV left by an earlier truncated numeric export.
    # Pending fits remain visible in coverage; they are not missing model files.
    tables["unavailable_exports"] = pd.DataFrame(columns=[
        "problem", "fold", "condition", "parameter", "value", "run", "reason"])
    return tables


@lru_cache(maxsize=8)
def _check_source(content, expected, original_source_file):
    with zipfile.ZipFile(BytesIO(content)) as newer, zipfile.ZipFile(original_source_file) as older:
        names = newer.namelist()
        order = (sorted(n for n in names if n.startswith("src/") and n.endswith(".py"))
                 + sorted(n for n in names if n.startswith("tools/") and n.endswith(".py"))
                 + ["requirements.txt"])
        digest = hashlib.sha256()
        for name in order:
            digest.update(name.encode())
            digest.update(newer.read(name))
        if digest.hexdigest() != expected:
            raise ValueError("Archived GPU source fingerprint mismatch.")
        for name in ("src/config.py", "src/training.py", "src/unlearning/methods.py",
                     "src/unlearning/targets.py", "src/models/circuits.py", "src/models/vqc.py",
                     "src/data/feature_randomization.py"):
            if newer.read(name) != older.read(name):
                raise ValueError("Scientific implementation changed: " + name)
        def variant(archive):
            tree = ast.parse(archive.read("src/ablations.py").decode("utf-8-sig"))
            node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_run_variant")
            return ast.dump(node, include_attributes=False)
        if variant(newer) != variant(older):
            raise ValueError("The archived variant-training algorithm changed.")


def _same(first, second):
    if isinstance(first, dict):
        for key, value in first.items():
            _same(value, second[key])
    elif isinstance(first, (int, float, list, tuple, np.ndarray)):
        np.testing.assert_allclose(first, second, atol=1e-11, rtol=1e-11)
    elif first != second:
        raise ValueError("Saved metric/reference metadata disagree.")


def numeric_row(root, record, problem, protocol):
    """Verify outcomes and lineage without fitting, simulation or optimizer recovery."""
    if record.get("scope") != "verified_numeric_review_only":
        raise ValueError("A numeric export cannot be presented as a complete model bundle.")
    manifest = json.loads(read_blob(root, record["manifest"]))
    if manifest.get("status") != "complete":
        raise ValueError("Only an originally completed fit can contribute numeric results.")
    identity = manifest["identity"]
    parameter, value = record["parameter"], float(record["value"])
    matches = [(p, v, s) for p, v, s in ablations.parameter_settings(problem.config.unlearning)
               if p == parameter and v == value]
    if len(matches) != 1:
        raise ValueError("Unknown nondefault parameter configuration.")
    setting = matches[0][2]
    expected = artifacts.json_value(replace(problem.config, unlearning=setting))
    if (identity["config"] != expected or record["problem"] != problem.key
            or record["fold"] != problem.fold or record["condition"] != problem.name
            or identity["parent_run"] != problem.parent["path"].name
            or identity["reference_run"] != problem.retrained["path"].name
            or identity["teacher_run"] != problem.baseline["path"].name
            or identity["parent_artifacts"] != problem.parent["manifest"]["artifact_sha256"]
            or identity["teacher_artifacts"] != problem.baseline["manifest"]["artifact_sha256"]
            or identity["code_fingerprint"] != protocol["code_fingerprint"]
            or identity["environment"] != protocol["environment"]
            or identity["execution"] != protocol["execution"]):
        raise ValueError("Numeric export configuration, lineage or provenance mismatch.")
    data = {}
    for name in CORE_FILES:
        entry = record["files"][name]
        if manifest["artifact_sha256"].get(name) != entry["sha256"]:
            raise ValueError("Review-file checksum differs from the original complete manifest.")
        data[name] = read_blob(root, entry)
    _check_source(data["source.zip"], protocol["code_fingerprint"], str(problem.parent["path"] / "source.zip"))
    def arrays(name):
        with np.load(BytesIO(data[name]), allow_pickle=False) as saved:
            return {key: saved[key].copy() for key in saved.files}
    predictions, weights, references = (arrays(name) for name in
                                      ("predictions.npz", "weights.npz", "references.npz"))
    metrics = json.loads(data["metrics.json"])
    history = pd.read_csv(BytesIO(data["history.csv"]))
    if history.step.max() != setting.training.steps or history.step.min() != 0:
        raise ValueError("The numeric export has no complete optimization history.")
    if weights["model"].shape != (72,) or not np.isfinite(weights["model"]).all():
        raise ValueError("Invalid saved model weights.")
    for key in ("test_sample_ids", "test_labels"):
        np.testing.assert_array_equal(predictions[key], problem.parent["predictions"][key])
    for key, expected_array in asdict(problem.references).items():
        np.testing.assert_array_equal(references[key], expected_array)
    teacher = json.loads(data["training_references.json"])
    original_teacher = artifacts.load_json(problem.baseline["path"] / "training_references.json")
    if teacher["imported_from"] != problem.baseline["path"].name or teacher["references"] != original_teacher["references"]:
        raise ValueError("The fixed teacher references changed.")
    target = make_forget_target(problem.references.calibration_probabilities, setting.forget_class, setting.beta)
    np.testing.assert_allclose(target, references["target"], atol=1e-14, rtol=0)
    np.testing.assert_allclose(target, metrics["target"], atol=1e-14, rtol=0)
    probabilities, labels = predictions["model__test"], predictions["test_labels"]
    scores = classification_metrics(labels, probabilities)
    _same(scores, metrics["models"]["model"])
    comparison = compare_to_retraining(labels, problem.retrained["predictions"]["model__test"], probabilities)
    _same(comparison, metrics["retraining_comparison"])
    _same(forgetting_changes(problem.parent["metrics"]["models"]["model"], scores), metrics["changes"])
    resources = json.loads(data["resources.json"])
    if (resources["actual_device"] != "GPU" or resources["last_result_devices"] != ["GPU"]
            or resources["actual_method"] != "statevector" or resources["expectation_mode"] != "exact"
            or resources["fallback_reason"] is not None or resources["supervised_updates"] != 0
            or resources["ablation_execution"] != protocol["execution"]):
        raise ValueError("The recorded GPU execution is inconsistent.")
    return {key: record[key] for key in ("problem", "fold", "condition", "parameter", "value", "run")} | {
        "status": "verified_numeric_export", "run_id": Path(record["run"]).name, "seed": 6304,
        **{key: getattr(setting, key) for key in (*ablations.DEFAULTS, "anchor_fraction")},
        **{key: scores[key] for key in ("retained_accuracy", "forget_recall", "forget_confidence")},
        **{f"recall_digit_{digit}": scores["recall_by_class"][str(digit)] for digit in range(3)},
        **{key: comparison[key] for key in ("full_kl_mean", "conditional_kl_mean")},
        **{f"target_{digit}": float(v) for digit, v in enumerate(target)},
        "artifact_scope": "verified_numeric_review_only", "actual_training_device": "GPU",
        "checkpoint_bundle_verified": False}


def study_tables(index_file, root, study):
    root = Path(root).resolve()
    index = artifacts.load_json(index_file)
    source = index["source_index"]
    source_index = json.loads(read_blob(root, source))
    protocol = source_index["protocol"]
    base = (root / index["base_index"]).resolve()
    if not base.is_relative_to(root / "results/ablations") or artifacts._file_digest(base) != index["base_sha256"]:
        raise ValueError("The original full-bundle ablation index changed.")
    _, summary = ablations.load_study(base, root)
    summary["artifact_scope"] = "complete_model_bundle"
    summary["actual_training_device"] = "CPU"
    summary["checkpoint_bundle_verified"] = True
    problems = {p.key: p for p in study.ablation_problems()}
    teachers = dict(zip(protocol["problems"], protocol["teachers"]))
    if (protocol["original_report"] != study.report_path.relative_to(root).as_posix()
            or protocol["original_source"] != study.source_fingerprint
            or teachers != {key: problem.baseline["path"].name for key, problem in problems.items()}
            or protocol["sweeps"] != artifacts.json_value(ablations.SWEEPS)
            or protocol["seed"] != 6304 or protocol["updates"] != 100):
        raise ValueError("The numeric export has a different scientific protocol.")
    rows = [numeric_row(root, record, problems[record["problem"]], protocol) for record in index["records"]]
    summary = pd.concat([summary, pd.DataFrame(rows)], ignore_index=True)
    tables = tables_from_summary(source_index, summary)
    coverage = tables["coverage"]
    claimed = {(r["problem"], r["parameter"], r["value"]) for r in source_index["records"]
               if r["parameter"] in ablations.DEFAULTS}
    full = {(r.problem, r.parameter, r.value) for r in summary.itertuples()
            if r.parameter in ablations.DEFAULTS and r.checkpoint_bundle_verified}
    coverage["recorded_complete_in_source"] = [tuple(row) in claimed for row in coverage[["problem", "parameter", "value"]].itertuples(index=False, name=None)]
    coverage["checkpoint_bundle_verified"] = [tuple(row) in full for row in coverage[["problem", "parameter", "value"]].itertuples(index=False, name=None)]
    tables["availability_summary"] = coverage.groupby("parameter", as_index=False).agg(
        planned=("completed", "size"), recorded_complete=("recorded_complete_in_source", "sum"),
        verified_numeric_results=("completed", "sum"), full_checkpoint_bundles=("checkpoint_bundle_verified", "sum"))
    tables["unavailable_exports"] = pd.DataFrame(index["unavailable"])
    return tables
