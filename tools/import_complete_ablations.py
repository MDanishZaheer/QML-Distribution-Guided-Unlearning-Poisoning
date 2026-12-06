"""Verify/import one ablation cohort; never execute downloaded code or fit models."""

import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import artifacts, ablations
from src.checkpoint_storage import _read_checkpoint
from src.evaluation.ablation_review import CORE_FILES, numeric_row
from src.evaluation.saved_results import protect_review
from src.fresh_study import FreshStudy
from src.updated_workflow import open_study
from tools.import_noisy_results import checked_members
from tools.import_ablation_review import safe_relative


def validate_checkpoint(run, problem, setting):
    """Check full Adam/RNG state and selected weights without running an optimizer."""
    state, _ = _read_checkpoint(run["path"] / "checkpoints/model.resume.json")
    identity = {"kind": "unlearning", "seed": problem.config.seed + 2000,
                "circuit": problem.config.circuit, "backend": problem.config.backend,
                "features": problem.arrays["train"], "references": problem.references,
                "config": setting, "method": "guided"}
    expected = artifacts.fingerprint({"version": 1, "training": setting.training, "metric": "objective",
                                      "initial_weights": problem.references.original_weights, "problem": identity})
    if (state["identity"] != expected or state["step"] != setting.training.steps
            or state["stopped"] or state["selection_metric"] != "objective"
            or not 0 <= state["best_step"] <= state["step"]
            or state["streams"]["actual_device"] != "GPU"):
        raise ValueError("Completed optimizer budget/identity/device does not match its frozen problem.")
    for name in ("weights", "best_weights", "first_moment", "second_moment"):
        value = np.asarray(state[name])
        if value.shape != (72,) or not np.isfinite(value).all():
            raise ValueError("Invalid saved optimizer vector: " + name)
    for name in ("minibatch_rng", "simulator_rng"):
        generator = np.random.default_rng()
        generator.bit_generator.state = state["streams"][name]
    np.testing.assert_array_equal(run["weights"]["model"], state["best_weights"])
    selected = artifacts.load_arrays(run["path"] / "checkpoints/model.npz")
    np.testing.assert_array_equal(selected["best_weights"], state["best_weights"])
    np.testing.assert_array_equal(selected["last_weights"], state["weights"])
    history = pd.DataFrame(state["history"])
    pd.testing.assert_frame_equal(run["history"].drop(columns="model").sort_index(axis=1),
                                  history.sort_index(axis=1), check_dtype=False,
                                  check_exact=False, atol=1e-12, rtol=1e-12)
    best = history[history.step == state["best_step"]]
    if len(best) != 1:
        raise ValueError("Selected checkpoint step is absent from its history.")
    np.testing.assert_allclose(best.objective.iloc[0], state["best_score"], atol=1e-12, rtol=1e-12)
    return state["step"]


def publish_new_files(root, payload):
    """Check all destinations first; identical files are reused and never overwritten."""
    root = Path(root).resolve()
    for relative, path in payload.items():
        destination = (root / safe_relative(relative)).resolve()
        if not destination.is_relative_to(root / "results"):
            raise ValueError("An import target leaves results.")
        if destination.exists() and destination.read_bytes() != path.read_bytes():
            raise ValueError("Existing artifact differs; import stopped: " + relative)
    copied = 0
    for relative, path in sorted(payload.items()):
        destination = root / relative
        if destination.exists():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        pending = destination.with_name(destination.name + ".importing")
        pending.write_bytes(path.read_bytes())
        if artifacts._file_digest(pending) != artifacts._file_digest(path):
            raise ValueError("Copied bytes failed read-back verification.")
        os.replace(pending, destination)
        copied += 1
    return copied


def import_extension(archive, source_index, *, root=ROOT):
    """Append unseen configurations to a derived review; retain original indexes."""
    root, archive = Path(root).resolve(), Path(archive).resolve()
    source_index = safe_relative(source_index)
    if not source_index.startswith("results/ablations/") or not source_index.endswith("/study.json"):
        raise ValueError("Select an original ablation study index.")
    digest = artifacts._file_digest(archive)
    audit_relative = f"results/reviews/import_{digest[:16]}/import.json"
    audit_path = root / audit_relative
    previous_audit = artifacts.load_json(audit_path) if audit_path.exists() else None
    # Repeating the same import uses its original base, avoiding nested self-references.
    selected = (previous_audit["base_selection"] if previous_audit is not None
                else artifacts.load_json(root / "results/ablations/review_selection.json"))
    base_path = (root / safe_relative(selected["index"])).resolve()
    if not base_path.is_relative_to(root / "results/ablations") or artifacts._file_digest(base_path) != selected["sha256"]:
        raise ValueError("Previously selected ablation index changed.")
    with protect_review(), zipfile.ZipFile(archive) as incoming, tempfile.TemporaryDirectory(prefix="qml_ablation_extension_") as temporary:
        staging = Path(temporary).resolve()
        names = set(checked_members(incoming))
        source_bytes = incoming.read("Colab/" + source_index)
        index = json.loads(source_bytes)
        base, summary = ablations.load_study(base_path, root)
        _, state = open_study(root, saved_only=True)
        study = FreshStudy(root, root / state["stages"]["primary"], progress=lambda s: print(s, flush=True))
        problems = {p.key: p for p in study.ablation_problems()}
        if (selected["primary_index"] != study.report_path.relative_to(root).as_posix()
                or selected["primary_sha256"] != artifacts._file_digest(study.report_path)):
            raise ValueError("The extension base is bound to a different primary study.")
        protocol = index["protocol"]
        scientific_keys = ("original_report", "original_source", "problems", "teachers", "sweeps", "seed", "updates")
        if (any(protocol[key] != base["protocol"][key] for key in scientific_keys)
                or protocol["original_report"] != study.report_path.relative_to(root).as_posix()
                or protocol["original_source"] != study.source_fingerprint
                or protocol["sweeps"] != artifacts.json_value(ablations.SWEEPS)
                or dict(zip(protocol["problems"], protocol["teachers"])) !=
                   {key: p.baseline["path"].name for key, p in problems.items()}):
            raise ValueError("The extension changes the registered scientific protocol.")
        def key(record):
            return record["problem"], record["parameter"], record["value"]
        retained = {key(record): record for record in base["records"]}
        if len(retained) != len(base["records"]):
            raise ValueError("Previously selected analysis has duplicate configurations.")
        payload, verified, new_records, incoming_seen, overlapping = {}, [], [], set(), 0
        def blob(data):
            sha = hashlib.sha256(data).hexdigest()
            path = staging / "results/ablation_reviews/validation/blobs" / sha
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            return {"path": path.relative_to(staging).as_posix(), "sha256": sha}
        for record in index["records"]:
            if key(record) in incoming_seen:
                raise ValueError("The incoming index repeats a configuration/fold.")
            incoming_seen.add(key(record))
            if record["parameter"] not in ablations.DEFAULTS:
                if key(record) not in retained or record["run"] != retained[key(record)]["run"]:
                    raise ValueError("The historical guided/uniform baseline changed.")
                continue
            relative = safe_relative(record["run"])
            if not relative.startswith("results/runs/ablations/") or len(Path(relative).parts) != 4:
                raise ValueError("An ablation run leaves its namespace.")
            prefix = "Colab/" + relative + "/"
            manifest_bytes = incoming.read(prefix + "manifest.json")
            manifest = json.loads(manifest_bytes)
            if manifest["status"] != "complete":
                raise ValueError("An unfinished fit cannot extend scientific coverage.")
            # Check exported bytes even for repeated attempts, but do not copy or count them.
            for name, expected in manifest["artifact_sha256"].items():
                safe_relative(name)
                if hashlib.sha256(incoming.read(prefix + name)).hexdigest() != expected:
                    raise ValueError("Incoming artifact checksum mismatch: " + relative + "/" + name)
            if key(record) in retained:
                overlapping += 1
                continue
            files = {}
            for name in manifest["artifact_sha256"]:
                data = incoming.read(prefix + name)
                path = staging / relative / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                payload[path.relative_to(staging).as_posix()] = path
                if name in CORE_FILES:
                    files[name] = blob(data)
            path = staging / relative / "manifest.json"
            path.write_bytes(manifest_bytes)
            payload[relative + "/manifest.json"] = path
            numeric_row(staging, {**record, "scope": "verified_numeric_review_only",
                        "manifest": blob(manifest_bytes), "files": files}, problems[record["problem"]], protocol)
            run = artifacts.load_run(staging / relative)
            if run["config"] != manifest["identity"]["config"]:
                raise ValueError("Run configuration differs from its manifest identity.")
            setting = next(s for p, v, s in ablations.parameter_settings(problems[record["problem"]].config.unlearning)
                           if p == record["parameter"] and v == record["value"])
            step = validate_checkpoint(run, problems[record["problem"]], setting)
            verified.append({"run": relative, "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "step": step})
            new_records.append(record)
            if len(verified) % 30 == 0:
                print(f"Verified {len(verified)} additional full ablation bundles.", flush=True)
        source_copy = f"results/reviews/import_{digest[:16]}/source_indexes/{Path(source_index).parent.name}.json"
        path = staging / source_copy
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(source_bytes)
        payload[source_copy] = path
        combined_relative = f"results/ablations/review_{digest[:16]}/study.json"
        records = [*base["records"], *new_records]
        combined = {"scope": "completed_bundle_review", "review_only": True, "complete": False,
                    "protocol": {k: protocol[k] for k in scientific_keys}, "records": records,
                    "source_indexes": [{"index": selected["index"], "sha256": selected["sha256"]},
                        {"index": source_copy, "sha256": hashlib.sha256(source_bytes).hexdigest(),
                         "original_archive_path": source_index, "original_complete": index["complete"]}],
                    "selection_rule": "Keep every previous configuration/fold; append only unseen completed configurations.",
                    "training_provenance": "Read each original model manifest; this derived review has no single training execution.",
                    "verification": audit_relative}
        artifacts.save_json(staging / combined_relative, combined)
        payload[combined_relative] = staging / combined_relative
        copied = publish_new_files(root, payload)
        _, checked = ablations.load_study(root / combined_relative, root)
        if checked.duplicated(["problem", "parameter", "value"]).any():
            raise ValueError("The combined review double counts a configuration.")
        count = sum(record["parameter"] in ablations.DEFAULTS for record in records)
        audit = {"archive": archive.name, "archive_sha256": digest, "base_selection": selected,
                 "source_index": source_copy, "selected_index": combined_relative, "verified_runs": verified,
                 "new_parameter_bundles": len(verified), "full_parameter_bundles": count,
                 "excluded_overlapping_attempts": overlapping, "copied_files_this_invocation": copied,
                 "selection_rule": combined["selection_rule"], "source_complete": index["complete"],
                 "training_performed": False, "predictions_generated": False, "provenance_preserved": True}
        artifacts.save_json(audit_path, audit)
        artifacts.save_json(root / "results/ablations/review_selection.json", {
            "index": combined_relative, "sha256": artifacts._file_digest(root / combined_relative),
            "primary_index": study.report_path.relative_to(root).as_posix(),
            "primary_sha256": artifacts._file_digest(study.report_path), "verification": audit_relative})
        print(json.dumps({k: audit[k] for k in ("new_parameter_bundles", "full_parameter_bundles",
                          "excluded_overlapping_attempts", "copied_files_this_invocation")}), flush=True)
        return root / combined_relative


def import_complete(archive, source_index, *, root=ROOT):
    root, archive = Path(root).resolve(), Path(archive).resolve()
    digest = artifacts._file_digest(archive)
    source_index = safe_relative(source_index)
    if not source_index.startswith("results/ablations/") or not source_index.endswith("/study.json"):
        raise ValueError("Select an original ablation study index.")
    with protect_review(), zipfile.ZipFile(archive) as incoming, tempfile.TemporaryDirectory(prefix="qml_full_import_") as temporary:
        staging = Path(temporary).resolve()
        names = set(checked_members(incoming))
        content = incoming.read("Colab/" + source_index)
        index = json.loads(content)
        _, state = open_study(root, saved_only=True)
        study = FreshStudy(root, root / state["stages"]["primary"], progress=lambda s: print(s, flush=True))
        problems = {p.key: p for p in study.ablation_problems()}
        protocol = index["protocol"]
        if (protocol["original_report"] != study.report_path.relative_to(root).as_posix()
                or protocol["original_source"] != study.source_fingerprint
                or dict(zip(protocol["problems"], protocol["teachers"])) !=
                   {key: p.baseline["path"].name for key, p in problems.items()}
                or protocol["seed"] != 6304 or protocol["updates"] != 100
                or protocol["sweeps"] != artifacts.json_value(ablations.SWEEPS)):
            raise ValueError("Incoming ablations use a different scientific protocol.")
        payload, verified, seen = {}, [], set()
        def blob(data):
            sha = hashlib.sha256(data).hexdigest()
            path = staging / "results/ablation_reviews/validation/blobs" / sha
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            return {"path": path.relative_to(staging).as_posix(), "sha256": sha}
        for record in index["records"]:
            relative = safe_relative(record["run"])
            if record["parameter"] not in ablations.DEFAULTS:
                artifacts.load_run(root / relative)
                continue
            key = (record["problem"], record["parameter"], float(record["value"]))
            if key in seen:
                raise ValueError("Duplicate configuration/fold in selected index.")
            seen.add(key)
            if not relative.startswith("results/runs/ablations/") or len(Path(relative).parts) != 4:
                raise ValueError("An ablation run leaves its namespace.")
            prefix = "Colab/" + relative + "/"
            manifest_bytes = incoming.read(prefix + "manifest.json")
            manifest = json.loads(manifest_bytes)
            if manifest["status"] != "complete":
                raise ValueError("The selected index includes an unfinished run.")
            if record.get("status") == "reused_completed":
                existing = artifacts.load_run(root / relative)
                if existing["manifest"] != manifest:
                    raise ValueError("Original completed model metadata changed.")
                continue
            files = {}
            for name, expected in manifest["artifact_sha256"].items():
                safe_relative(name)
                data = incoming.read(prefix + name)
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError("Incoming model checksum mismatch: " + relative + "/" + name)
                path = staging / relative / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                payload[path.relative_to(staging).as_posix()] = path
                if name in CORE_FILES:
                    files[name] = blob(data)
            manifest_path = staging / relative / "manifest.json"
            manifest_path.write_bytes(manifest_bytes)
            payload[relative + "/manifest.json"] = manifest_path
            candidate = {**record, "scope": "verified_numeric_review_only", "manifest": blob(manifest_bytes), "files": files}
            numeric_row(staging, candidate, problems[record["problem"]], protocol)
            run = artifacts.load_run(staging / relative)
            if run["config"] != manifest["identity"]["config"]:
                raise ValueError("Saved config differs from the original model identity.")
            setting = next(s for p, v, s in ablations.parameter_settings(problems[record["problem"]].config.unlearning)
                           if p == record["parameter"] and v == record["value"])
            step = validate_checkpoint(run, problems[record["problem"]], setting)
            verified.append({"run": relative, "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "step": step})
            if len(verified) % 50 == 0:
                print(f"Verified {len(verified)} new full ablation bundles.", flush=True)
        path = staging / source_index
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        payload[source_index] = path
        compatibility = str(Path(source_index).parent / "numerical_compatibility.json").replace("\\", "/")
        if "Colab/" + compatibility in names:
            path = staging / compatibility
            path.write_bytes(incoming.read("Colab/" + compatibility))
            payload[compatibility] = path
        # Check every target before changing any project model. Existing bytes are immutable.
        for relative, path in payload.items():
            destination = (root / relative).resolve()
            if not destination.is_relative_to(root / "results"):
                raise ValueError("An import target leaves results.")
            if destination.exists() and destination.read_bytes() != path.read_bytes():
                raise ValueError("Existing artifact differs; import stopped: " + relative)
        copied = 0
        for relative, path in sorted(payload.items()):
            destination = root / relative
            if destination.exists():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            pending = destination.with_name(destination.name + ".importing")
            pending.write_bytes(path.read_bytes())
            if artifacts._file_digest(pending) != artifacts._file_digest(path):
                raise ValueError("Copied bytes failed read-back verification.")
            os.replace(pending, destination)
            copied += 1
        _, summary = ablations.load_study(root / source_index, root)
        if summary.duplicated(["problem", "parameter", "value"]).any():
            raise ValueError("Imported analysis contains duplicate configurations.")
        audit = {"archive": archive.name, "archive_sha256": digest, "selected_index": source_index,
                 "primary_index": study.report_path.relative_to(root).as_posix(), "verified_runs": verified,
                 "full_parameter_bundles": len(seen), "new_parameter_bundles": len(verified),
                 "copied_files_this_invocation": copied, "source_completion_flag": index["complete"],
                 "training_performed": False, "predictions_generated": False, "provenance_preserved": True,
                 "selection_rule": "Preserve the previously selected, most complete three-worker cohort; exclude duplicate cohorts."}
        audit_path = root / "results/reviews" / ("import_" + digest[:16]) / "import.json"
        artifacts.save_json(audit_path, audit)
        artifacts.save_json(root / "results/ablations/review_selection.json", {
            "index": source_index, "sha256": artifacts._file_digest(root / source_index),
            "primary_index": audit["primary_index"], "primary_sha256": artifacts._file_digest(study.report_path),
            "verification": audit_path.relative_to(root).as_posix()})
        print(json.dumps({k: audit[k] for k in ("full_parameter_bundles", "new_parameter_bundles", "copied_files_this_invocation",
                                               "source_completion_flag", "training_performed")}), flush=True)
        return root / source_index


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("--source-index", required=True)
    parser.add_argument("--extend-selection", action="store_true", help="Keep prior results; add only unseen configurations.")
    arguments = parser.parse_args()
    action = import_extension if arguments.extend_selection else import_complete
    action(arguments.archive, arguments.source_index)
