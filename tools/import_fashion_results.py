"""Import only verified Fashion artifacts; preserve every existing MNIST selection."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import artifacts
from src.data.fashion_mnist import load_fashion_mnist
from src.evaluation.fashion_review import FashionReview, inside, same, array_fingerprint
from src.evaluation.saved_results import protect_review
from tools.import_noisy_results import checked_members


def publish(root, payload):
    """Preflight all collisions, then publish missing bytes only, with read-back hashes."""
    root = Path(root).resolve()
    destinations = {}
    for relative, source in payload.items():
        target = inside(root, relative)
        if not any(target.is_relative_to(root / namespace) for namespace in ("results", "data")):
            raise ValueError("Import destination is outside data/results.")
        if target.exists() and artifacts._file_digest(target) != artifacts._file_digest(source):
            raise ValueError("Existing artifact would be overwritten: " + relative)
        destinations[relative] = target
    copied = 0
    for relative, target in destinations.items():
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive create also protects against a concurrent import overwriting files.
        with target.open("xb") as out, payload[relative].open("rb") as source:
            import shutil
            shutil.copyfileobj(source, out)
        same(artifacts._file_digest(target), artifacts._file_digest(payload[relative]), "published bytes")
        copied += 1
    return copied


def verify_inputs(review):
    raw, _ = load_fashion_mnist(review.root / "data/raw", download=False)
    lookup = {value: index for index, value in enumerate(raw.sample_ids)}
    checked, poisoned_ids = {}, {}
    for key, condition in review.conditions.items():
        split = artifacts.load_json(review.root / condition["split_manifest"])
        parts = {name: raw.subset(np.array([lookup[value] for value in split[name]["sample_ids"]]))
                 for name in ("train", "validation", "test")}
        from src.data.dataset import DatasetSplits
        same(DatasetSplits(**parts).fingerprint(), split["fingerprint"], "official raw-data split")
        for name, part in parts.items():
            np.testing.assert_array_equal(part.labels, split[name]["labels"])
        directory = review.root / condition["annotated_dataset"]
        if directory not in checked:
            arrays = artifacts.load_arrays(directory / "images.npz")
            metadata = artifacts.load_json(directory / "metadata.json")
            annotation = pd.read_csv(directory / "annotations.csv")
            same(metadata, condition["poisoning"], "annotated metadata")
            same(metadata["original_fingerprint"], parts["train"].fingerprint(), "original image fingerprint")
            same(metadata["observed_fingerprint"], array_fingerprint(arrays["images"],
                arrays["observed_labels"], arrays["sample_ids"]), "observed signed-array fingerprint")
            np.testing.assert_array_equal(arrays["sample_ids"], parts["train"].sample_ids)
            np.testing.assert_array_equal(arrays["original_labels"], parts["train"].labels)
            for column, name in (("sample_id", "sample_ids"), ("original_label", "original_labels"),
                                 ("observed_label", "observed_labels"), ("is_poisoned", "is_poisoned")):
                np.testing.assert_array_equal(annotation[column], arrays[name])
            config = metadata["config"]
            eligible = np.flatnonzero(arrays["original_labels"] == 2)
            count = int(np.floor(config["rate"] * len(eligible)))
            expected = np.zeros(len(arrays["sample_ids"]), bool)
            if config["kind"] != "none":
                expected[np.random.default_rng(6304).permutation(eligible)[:count]] = True
            np.testing.assert_array_equal(arrays["is_poisoned"], expected)
            labels = parts["train"].labels.copy()
            if config["kind"] == "label_flip":
                labels[expected] = 0
                np.testing.assert_array_equal(arrays["images"], parts["train"].images)
            elif config["kind"] == "feature_randomization":
                from src.data.feature_randomization import FeaturePoisonConfig, feature_variant
                generated = feature_variant(parts["train"], FeaturePoisonConfig(**config))
                np.testing.assert_allclose(arrays["images"], generated.observed.images, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(labels, arrays["observed_labels"])
            checked[directory] = arrays
        arrays = checked[directory]
        parent = condition["models"]["poisoned"]
        saved = review.features(parent)
        np.testing.assert_array_equal(saved["train_labels"], arrays["observed_labels"])
        same(parent["manifest"]["identity"]["train_fingerprint"],
            parts["train"].fingerprint() if condition["config"]["poison"]["kind"] == "none"
            else condition["poisoning"]["observed_fingerprint"], "parent numeric-input binding")
        retained = condition["models"]["retrained_poisoned"]
        same(retained["manifest"]["identity"]["train_fingerprint"],
            parts["train"].subset(parts["train"].labels != 2).fingerprint(), "true-Shirt-removal reference")
        poison = condition["config"]["poison"]
        if poison["kind"] != "none":
            pair = condition["config"]["data"]["fold"], poison["rate"]
            ids = arrays["sample_ids"][arrays["is_poisoned"]]
            if pair in poisoned_ids:
                np.testing.assert_array_equal(ids, poisoned_ids[pair])
            poisoned_ids[pair] = ids
    return len(checked)


def import_archive(archive, *, root=ROOT):
    root, archive = Path(root).resolve(), Path(archive).resolve()
    digest = artifacts._file_digest(archive)
    audit_relative = f"results/reviews/import_{digest[:16]}"
    # These immutable selections must remain byte-for-byte unchanged.
    preserve = [root / "results/updated_studies/latest.json", root / "results/ablations/review_selection.json"]
    before = {p: p.read_bytes() for p in preserve if p.exists()}
    with protect_review(), ZipFile(archive) as incoming, TemporaryDirectory(prefix="qml_fashion_import_") as temporary:
        staging = Path(temporary).resolve()
        names = set(checked_members(incoming))
        masters = [n for n in names if "/results/updated_studies/fashion_mnist/" in n and n.endswith("/study.json")]
        if len(masters) != 1:
            raise ValueError("Select exactly one Fashion master study from this archive.")
        master_name = masters[0]
        master = json.loads(incoming.read(master_name))
        stages = dict(master["stages"])
        primary = json.loads(incoming.read("Colab/" + stages["primary"]))
        conditions = [json.loads(incoming.read("Colab/" + row["path"])) for row in primary["conditions"].values()]
        run_paths = {p for c in conditions for group in ("models", "unlearned") for p in c[group].values()}
        for stage in ("ablations", "mechanisms"):
            record = json.loads(incoming.read("Colab/" + stages[stage]))
            run_paths.update(row["run"] for row in record["records"])
        noisy = []
        for name in names:
            if "/results/noisy_training/" in name and name.endswith("/study.json"):
                record = json.loads(incoming.read(name))
                if record["protocol"]["original_report"] == stages["primary"]:
                    noisy.append((name, record))
        if len(noisy) > 1:
            raise ValueError("Ambiguous Fashion noisy-training cohorts.")
        noisy_index = noisy[0][0].removeprefix("Colab/") if noisy else None
        if noisy:
            run_paths.update(v["run"] for group in ("supervised", "unlearned") for v in noisy[0][1][group].values())
        directories = {str(Path(master_name.removeprefix("Colab/")).parent).replace("\\", "/"),
            *[str(Path(path).parent).replace("\\", "/") for path in stages.values()], *run_paths,
            *[c["annotated_dataset"] for c in conditions], "data/raw/fashion_mnist", "data/fashion_mnist",
            "data/splits/fashion_mnist", "results/class_overlap/4844e228aaa86045"}
        if noisy_index:
            directories.add(str(Path(noisy_index).parent).replace("\\", "/"))
        explicit = {c["split_manifest"] for c in conditions}
        payload, unfinished = {}, []
        # Preserve unfinished noisy starts as recovery-only bytes, not completed models.
        for name in names:
            if "/results/runs/noisy_supervised/" in name and name.endswith("/manifest.json"):
                record = json.loads(incoming.read(name))
                if record["status"] != "complete" and record["identity"].get("code_fingerprint") == master["identity"]["source"]:
                    unfinished.append(name.removeprefix("Colab/").removesuffix("/manifest.json"))
        for name in sorted(names):
            if not name.startswith("Colab/"):
                continue
            relative = name.removeprefix("Colab/")
            if "__pycache__" in relative or relative.endswith((".pyc", ".tmp", ".importing")):
                continue
            chosen = relative in explicit or any(relative.startswith(directory + "/") for directory in directories)
            recovery = any(relative.startswith(directory + "/") for directory in unfinished)
            if not chosen and not recovery:
                continue
            target_relative = relative if chosen else audit_relative + "/unfinished/" + relative
            target = inside(staging, target_relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(incoming.read(name))
            payload[target_relative] = target
        print(f"Staged {len(payload)} Fashion files; validating full saved bundles.", flush=True)
        review = FashionReview(staging, master_name.removeprefix("Colab/"), noisy_index=noisy_index, progress=print)
        coverage = review.verify_extensions()
        annotated_count = verify_inputs(review)
        # Preserve the execution notebook as inert archival material, never execute it.
        notebook_relative = audit_relative + "/source_notebook.ipynb"
        target = inside(staging, notebook_relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        if "Colab/main_project.ipynb" in names:
            target.write_bytes(incoming.read("Colab/main_project.ipynb"))
            payload[notebook_relative] = target
        copied = publish(root, payload)
        for path, content in before.items():
            if path.read_bytes() != content:
                raise ValueError("MNIST selection changed during import.")
        master_relative = master_name.removeprefix("Colab/")
        selected_files = [master_relative, *stages.values(), *([noisy_index] if noisy_index else [])]
        report = {"archive": archive.name, "archive_sha256": digest, "master": master_relative,
            "noisy_index": noisy_index, "coverage": coverage.to_dict("records"),
            "verified_model_bundles": len(review.runs), "verified_final_optimizer_states": len(review.checked_optimizers),
            "verified_annotated_variants": annotated_count, "unfinished_starts_preserved": len(unfinished),
            "source_fingerprint": review.source_fingerprint, "files": len(payload), "copied_files": copied,
            "mnist_selections_unchanged": True, "research_fitting_performed": False,
            "simulations_performed": False, "incoming_source_executed": False,
            "execution_notebook_included": "Colab/main_project.ipynb" in names,
            "payload_sha256": {name: artifacts._file_digest(path) for name, path in payload.items()}}
        artifacts.save_json(root / audit_relative / "fashion_import.json", report)
        selection = {"master": master_relative, "noisy_index": noisy_index,
            "import_audit": audit_relative + "/fashion_import.json",
            "files": {name: artifacts._file_digest(root / name) for name in selected_files}}
        artifacts.save_json(root / "results/datasets/fashion_mnist/selection.json", selection)
        print(coverage.to_string(index=False), flush=True)
        print("Fashion import complete; MNIST selections unchanged.", flush=True)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    import_archive(args.archive)
