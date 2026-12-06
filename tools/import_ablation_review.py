"""Import a truncated ablation export for numeric review, never optimizer recovery."""

from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import artifacts, ablations
from src.evaluation.ablation_review import CORE_FILES, numeric_row
from src.evaluation.saved_results import protect_review
from src.fresh_study import FreshStudy
from src.updated_workflow import open_study


def safe_relative(value):
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
        raise ValueError("Unsafe archived artifact path.")
    return value


def import_review(archive, source_index, *, root=ROOT):
    root, archive = Path(root).resolve(), Path(archive).resolve()
    digest = artifacts._file_digest(archive)
    namespace = f"results/ablation_reviews/{digest[:16]}"
    with protect_review(), zipfile.ZipFile(archive) as incoming, tempfile.TemporaryDirectory(prefix="qml_numeric_review_") as temporary:
        staging = Path(temporary).resolve()
        names = set()
        for info in incoming.infolist():
            safe_relative(info.filename)
            if stat.S_ISLNK(info.external_attr >> 16) or info.filename.casefold() in names:
                raise ValueError("Linked or duplicate archive entry.")
            names.add(info.filename.casefold())
        names = {i.filename for i in incoming.infolist() if not i.is_dir()}
        source_index = safe_relative(source_index)
        source_bytes = incoming.read("Colab/" + source_index)
        index = json.loads(source_bytes)
        _, state = open_study(root, saved_only=True)
        study = FreshStudy(root, root / state["stages"]["primary"], progress=lambda s: print(s, flush=True))
        problems = {p.key: p for p in study.ablation_problems()}
        base_relative = "results/ablations/f10432b54a76df8a/study.json"
        _, base_summary = ablations.load_study(root / base_relative, root)
        seen = set(zip(base_summary.problem, base_summary.parameter, base_summary.value))
        protocol = index["protocol"]
        teachers = dict(zip(protocol["problems"], protocol["teachers"]))
        if (protocol["original_report"] != study.report_path.relative_to(root).as_posix()
                or protocol["original_source"] != study.source_fingerprint
                or teachers != {key: p.baseline["path"].name for key, p in problems.items()}
                or protocol["seed"] != 6304 or protocol["updates"] != 100
                or protocol["sweeps"] != artifacts.json_value(ablations.SWEEPS)):
            raise ValueError("The supplied sweep has different scientific inputs/settings.")
        content_sources = defaultdict(list)
        # An identical, hash-verified file can restore a missing shared teacher
        # or source snapshot. No metadata, predictions or checkpoints are fabricated.
        for name in names:
            if name.startswith("Colab/results/runs/") and name.endswith("/manifest.json"):
                manifest = json.loads(incoming.read(name))
                if manifest.get("status") != "complete":
                    continue
                prefix = name.removesuffix("manifest.json")
                for relative, sha in manifest.get("artifact_sha256", {}).items():
                    member = prefix + safe_relative(relative)
                    if member in names:
                        content_sources[sha].append(("zip", member))
        for file in (root / "results/runs").glob("*/*/manifest.json"):
            manifest = artifacts.load_json(file)
            if manifest.get("status") != "complete":
                continue
            for relative, sha in manifest.get("artifact_sha256", {}).items():
                path = (file.parent / safe_relative(relative)).resolve()
                if not path.is_relative_to(root / "results/runs"):
                    raise ValueError("A local model artifact leaves the project.")
                if path.is_file():
                    content_sources[sha].append(("local", path))
        def blob(content):
            sha = hashlib.sha256(content).hexdigest()
            relative = namespace + "/blobs/" + sha
            path = staging / relative
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            return {"path": relative, "sha256": sha}
        def artifact(prefix, name, expected):
            member = prefix + name
            if member in names:
                content = incoming.read(member)
                if hashlib.sha256(content).hexdigest() != expected:
                    raise ValueError("An available source artifact has a bad checksum: " + name)
                return content, "original_member"
            for kind, path in content_sources.get(expected, []):
                content = incoming.read(path) if kind == "zip" else path.read_bytes()
                if hashlib.sha256(content).hexdigest() == expected:
                    return content, "identical_hash_verified_copy"
            raise FileNotFoundError("Missing exported artifact: " + name)
        selected, unavailable, restored = [], [], Counter()
        for record in index["records"]:
            if record["parameter"] not in ablations.DEFAULTS:
                continue
            key = (record["problem"], record["parameter"], float(record["value"]))
            if key in seen:
                if record.get("status") != "reused_completed":
                    raise ValueError("A new variant duplicates an already verified configuration.")
                continue
            prefix = "Colab/" + safe_relative(record["run"]) + "/"
            try:
                if prefix + "manifest.json" not in names:
                    raise FileNotFoundError("Missing original completed-model manifest")
                manifest_bytes = incoming.read(prefix + "manifest.json")
                manifest = json.loads(manifest_bytes)
                files, recovered = {}, Counter()
                for name in CORE_FILES:
                    content, origin = artifact(prefix, name, manifest["artifact_sha256"][name])
                    files[name] = blob(content)
                    recovered[origin] += 1
                candidate = {**record, "scope": "verified_numeric_review_only",
                             "manifest": blob(manifest_bytes), "files": files,
                             "missing_full_bundle_files": [name for name in manifest["artifact_sha256"]
                                                           if prefix + name not in names]}
                numeric_row(staging, candidate, problems[record["problem"]], protocol)
                selected.append(candidate)
                seen.add(key)
                restored.update(recovered)
            except (FileNotFoundError, ValueError, KeyError, AssertionError) as error:
                unavailable.append({key: record[key] for key in ("problem", "fold", "condition", "parameter", "value", "run")} |
                                   {"reason": f"{type(error).__name__}: {error}"})
            if (len(selected) + len(unavailable)) % 50 == 0:
                print(f"Numeric exports checked: {len(selected)} verified; {len(unavailable)} unavailable", flush=True)
        if not selected:
            raise ValueError("No new numeric exports passed validation; the existing review was left unchanged.")
        review = {"scope": "verified_numeric_review_only", "complete": False,
                  "archive": archive.name, "archive_sha256": digest,
                  "primary_index": study.report_path.relative_to(root).as_posix(),
                  "primary_sha256": artifacts._file_digest(study.report_path),
                  "base_index": base_relative, "base_sha256": artifacts._file_digest(root / base_relative),
                  "source_index": blob(source_bytes), "records": selected, "unavailable": unavailable,
                  "new_full_checkpoint_bundles_imported": 0,
                  "shared_artifact_recovery": dict(restored), "training_performed": False,
                  "predictions_generated": False, "training_provenance_preserved": True}
        relative_index = namespace + "/study.json"
        artifacts.save_json(staging / relative_index, review)
        referenced = {relative_index, review["source_index"]["path"]}
        for record in selected:
            referenced.add(record["manifest"]["path"])
            referenced.update(entry["path"] for entry in record["files"].values())
        for relative in referenced:
            destination = (root / relative).resolve()
            if not destination.is_relative_to(root / "results/ablation_reviews"):
                raise ValueError("Import target leaves the numeric-review namespace.")
            if destination.exists() and destination.read_bytes() != (staging / relative).read_bytes():
                raise ValueError("An existing review artifact differs; nothing was overwritten.")
        copied = 0
        for relative in sorted(referenced):
            destination = root / relative
            if destination.exists():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            pending = destination.with_name(destination.name + ".importing")
            shutil.copyfile(staging / relative, pending)
            if artifacts._file_digest(pending) != artifacts._file_digest(staging / relative):
                raise ValueError("Imported bytes failed verification.")
            os.replace(pending, destination)
            copied += 1
        artifacts.save_json(root / "results/ablation_reviews/latest.json", {
            "index": relative_index, "sha256": artifacts._file_digest(root / relative_index)})
        print(json.dumps({"verified_new_numeric_results": len(selected), "unavailable_new_exports": len(unavailable),
                          "existing_full_parameter_models": 186, "copied_unique_files": copied,
                          "selected_review": relative_index}), flush=True)
        return root / relative_index


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("--source-index", required=True)
    args = parser.parse_args()
    import_review(args.archive, args.source_index)
