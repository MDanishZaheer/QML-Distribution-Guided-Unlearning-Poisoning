"""Validation-only PCA screening before changing the quantum architecture.

Classical probes test the representation, not quantum classifier performance.
The copied data helpers preserve the parent's normalization and poisoning rules.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
import uuid
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from src.data.dataset import (
    ImageDataset, MNIST_SHA256, balanced_subset, download_mnist, make_cv_splits,
)
from src.data.feature_randomization import (
    FeaturePoisonConfig, UnitInputPreprocessor, feature_variant, unit_inputs,
)
from src.config import PoisonConfig


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "validation_feature_screen_v1"


@dataclass(frozen=True)
class PilotConfig:
    seed: int = 6304
    per_class: int = 333
    n_folds: int = 3
    validation_fraction: float = 0.2
    components: tuple[int, ...] = (2, 3, 4, 6, 8, 12, 16, 24, 32)
    diagnostic_rates: tuple[float, ...] = (0.01, 0.05, 0.10)
    tolerance_pp: float = 2.0
    cpu_threads: int = 4

    def __post_init__(self):
        if self.seed != 6304:
            raise ValueError("Keep the project seed fixed at 6304.")
        if self.per_class < 10 or self.n_folds < 2:
            raise ValueError("Use at least 10 records per digit and two folds.")
        if not 0 < self.validation_fraction < 0.5:
            raise ValueError("Invalid inner validation fraction.")
        if not self.components or tuple(sorted(set(self.components))) != self.components:
            raise ValueError("Component counts must be unique and increasing.")
        if min(self.components) < 1 or 4 not in self.components:
            raise ValueError("Include the current four-feature representation.")
        if any(not 0 < rate <= 0.10 for rate in self.diagnostic_rates):
            raise ValueError("Pilot corruption diagnostics use positive rates up to 10%.")
        if self.tolerance_pp < 0 or self.cpu_threads < 1:
            raise ValueError("Invalid tolerance or thread count.")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def digest(value):
    encoded = json.dumps(value, sort_keys=True, default=_json_value, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=_json_value,
                                    allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def runtime_info():
    packages = {}
    for name in ("numpy", "scipy", "scikit-learn", "pandas", "matplotlib", "joblib"):
        packages[name] = importlib.metadata.version(name)
    devices = {"pilot_device": "CPU", "python": platform.python_version(),
               "platform": platform.platform(), "packages": packages}
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        devices["gpu_inventory"] = result.stdout.strip() or result.stderr.strip()
    except (OSError, subprocess.TimeoutExpired):
        devices["gpu_inventory"] = "NVIDIA inventory unavailable"
    # Inventory only: no simulator or quantum circuit is executed here.
    try:
        from qiskit_aer import AerSimulator
        devices["aer_devices"] = list(AerSimulator().available_devices())
    except ImportError:
        devices["aer_devices"] = "Aer not installed; classical screening does not require it"
    return devices


def ensure_archive(root=ROOT, *, source_archive=None, download=False):
    """Read/copy a verified archive; downloads require the explicit flag."""
    root = Path(root).resolve()
    destination = root / "data/raw/mnist.npz"
    if not destination.exists() and source_archive is not None:
        source = Path(source_archive).resolve()
        if file_hash(source) != MNIST_SHA256:
            raise ValueError("The supplied MNIST archive failed its checksum.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".npz.tmp")
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    if not destination.exists() and download:
        destination = download_mnist(root / "data/raw")
    if not destination.exists():
        raise FileNotFoundError("Put mnist.npz in data/raw or explicitly enable download.")
    if file_hash(destination) != MNIST_SHA256:
        raise ValueError("MNIST checksum mismatch; the cache will not be replaced silently.")
    return destination


def prepare_data(archive, config):
    # Official test images are not loaded or scored during feature selection.
    with np.load(archive, allow_pickle=False) as arrays:
        labels = arrays["y_train"]
        indices = np.flatnonzero(np.isin(labels, (0, 1, 2)))
        pool = ImageDataset(
            arrays["x_train"][indices], labels[indices],
            np.array([f"mnist_train_{index:05d}" for index in indices]),
        )
    selected = balanced_subset(pool, config.per_class, config.seed)
    folds = make_cv_splits(selected, config.n_folds,
                           config.validation_fraction, config.seed)
    if max(config.components) > min(len(fold.train) for fold in folds):
        raise ValueError("The largest PCA dimension exceeds the training sample count.")
    return selected, folds


def fit_preprocessor(training, n_components, seed=6304):
    preprocessing = UnitInputPreprocessor(seed)
    preprocessing.pca = PCA(n_components=n_components, svd_solver="randomized",
                            random_state=seed)
    preprocessing.fit(training.images, training.sample_ids)
    return preprocessing


def build_probe(name, seed=6304):
    # Fixed C=1 for both probes. There is no hyperparameter grid or test tuning.
    if name == "logistic":
        estimator = LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
    elif name == "rbf_svm":
        estimator = SVC(C=1.0, kernel="rbf", gamma="scale", random_state=seed)
    else:
        raise ValueError(f"Unknown probe: {name}")
    return make_pipeline(StandardScaler(), estimator)


def validation_metrics(labels, predictions):
    recalls = recall_score(labels, predictions, labels=[0, 1, 2], average=None, zero_division=0)
    retained = np.isin(labels, (0, 1))
    return {
        "validation_accuracy": float(accuracy_score(labels, predictions)),
        "validation_balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "validation_retained_accuracy": float(accuracy_score(labels[retained], predictions[retained])),
        **{f"validation_recall_{label}": float(recalls[label]) for label in range(3)},
    }


def source_files(root):
    return {path.relative_to(root).as_posix(): file_hash(path)
            for path in sorted((root / "src").rglob("*.py"))}


def _verify_files(directory, checksums):
    for relative, expected in checksums.items():
        path = (directory / relative).resolve()
        if not path.is_relative_to(directory.resolve()) or not path.is_file():
            raise ValueError(f"Missing or unsafe artifact: {relative}")
        if file_hash(path) != expected:
            raise ValueError(f"Artifact checksum mismatch: {relative}")


def _load_fit(directory, identity):
    receipt = directory / "complete.json"
    if not receipt.exists():
        return None
    saved = read_json(receipt)
    if saved["identity"] != identity:
        raise ValueError("Incompatible completed probe; refusing to overwrite it.")
    _verify_files(directory, saved["checksums"])
    return read_json(directory / "metrics.json")


def _fit_probe(directory, identity, model, train_x, train_y, validation_x,
               validation_y, validation_ids, metadata):
    cached = _load_fit(directory, identity)
    if cached is not None:
        return cached, "loaded"
    started = time.perf_counter()
    model.fit(train_x, train_y)
    predictions = model.predict(validation_x)
    row = {**metadata, **validation_metrics(validation_y, predictions),
           "fit_seconds": time.perf_counter() - started}
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / "model.joblib")
    np.savez_compressed(directory / "validation_predictions.npz", labels=validation_y,
                        predictions=predictions, sample_ids=validation_ids)
    write_json(directory / "metrics.json", row)
    checksums = {name: file_hash(directory / name) for name in
                 ("model.joblib", "validation_predictions.npz", "metrics.json")}
    # This final atomic receipt commits a complete fit. Interrupted fits restart
    # individually; completed fits remain usable when another probe is interrupted.
    write_json(directory / "complete.json", {"identity": identity, "checksums": checksums})
    return row, "fitted"


def poison_counts(folds, rates, seed=6304):
    rows, membership = [], []
    for fold_index, fold in enumerate(folds):
        for attack in ("label_flip", "feature_randomization"):
            for rate in rates:
                setting = (FeaturePoisonConfig(rate=rate, seed=seed) if
                           attack == "feature_randomization" else
                           PoisonConfig(kind="label_flip", rate=rate, seed=seed))
                variant = feature_variant(fold.train, setting)
                count = int(variant.is_poisoned.sum())
                rows.append({"fold": fold_index, "attack": attack,
                             "requested_rate_percent": 100 * rate,
                             "n_training": len(fold.train), "eligible_count": variant.eligible_count,
                             "poisoned_count": count,
                             "realized_eligible_percent": 100 * count / variant.eligible_count,
                             "realized_training_percent": 100 * count / len(fold.train),
                             "observed_forget_count": int((variant.observed.labels == 2).sum())})
                for index in np.flatnonzero(variant.is_poisoned):
                    membership.append({"fold": fold_index, "attack": attack,
                                       "requested_rate_percent": 100 * rate,
                                       "sample_id": str(fold.train.sample_ids[index]),
                                       "original_label": int(fold.train.labels[index]),
                                       "observed_label": int(variant.observed.labels[index])})
    return pd.DataFrame(rows), pd.DataFrame(membership)


def corruption_diagnostics(training, clean_preprocessor, rates, n_components, seed):
    """Training-only diagnostics, not an attack-success score or selection rule."""
    rows = []
    for rate in rates:
        variant = feature_variant(training, FeaturePoisonConfig(rate=rate, seed=seed))
        mask = variant.is_poisoned
        count = int(mask.sum())
        row = {"n_components": n_components, "requested_rate_percent": 100 * rate,
               "poisoned_count": count}
        if count == 0:
            rows.append({**row, "status": "zero_poisoned_records"})
            continue
        original = training.images[mask]
        corrupted = variant.observed.images[mask]
        input_delta = unit_inputs(corrupted) - unit_inputs(original)
        projected_delta = input_delta @ clean_preprocessor.pca.components_.T
        input_energy = np.sum(input_delta**2, axis=1)
        fraction = np.sum(projected_delta**2, axis=1) / input_energy
        original_angles = clean_preprocessor.transform(original)
        corrupt_angles = clean_preprocessor.transform(corrupted)
        scores = clean_preprocessor.pca.transform(unit_inputs(corrupted))
        unclipped = scores * clean_preprocessor.scaler.scale_ + clean_preprocessor.scaler.min_
        refitted = fit_preprocessor(variant.observed, n_components, seed)
        overlap = np.linalg.norm(clean_preprocessor.pca.components_ @
                                 refitted.pca.components_.T, "fro")**2
        rows.append({
            **row, "status": "complete",
            "mean_input_l2_change": float(np.linalg.norm(input_delta, axis=1).mean()),
            "mean_projected_energy_fraction": float(fraction.mean()),
            "mean_angle_l2_change": float(np.linalg.norm(corrupt_angles - original_angles, axis=1).mean()),
            "corrupt_records_requiring_clipping_fraction": float(np.any(
                (unclipped < 0) | (unclipped > np.pi), axis=1).mean()),
            "refitted_subspace_distance": float(np.sqrt(max(0.0, 1 - overlap / n_components))),
        })
    return rows


def summarize(metrics):
    keys = ["representation", "n_components", "model"]
    measures = [column for column in metrics if column.startswith("validation_")]
    rows = []
    for key, group in metrics.groupby(keys, sort=True):
        row = dict(zip(keys, key))
        row["n_folds"] = int(group.fold.nunique())
        for measure in measures:
            row[f"{measure}_mean"] = float(group[measure].mean())
            row[f"{measure}_fold_sd"] = float(group[measure].std(ddof=1))
        row["variance_retained_mean"] = float(group.variance_retained.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def select_candidate(summary, tolerance_pp=2.0):
    """Predeclared practical tolerance, not a statistical significance test."""
    scores = summary.loc[summary.representation == "pca_angles"].pivot(
        index="n_components", columns="model", values="validation_balanced_accuracy_mean")
    if scores.empty or scores.isna().any().any():
        raise ValueError("Selection requires matched coverage for both probes.")
    gaps = 100 * (scores.max(axis=0) - scores)
    accepted = gaps.le(tolerance_pp + 1e-12).all(axis=1)
    smallest = int(scores.index[accepted].min()) if accepted.any() else None
    four_ok = bool(accepted.loc[4])
    minimax = int(gaps.max(axis=1).sort_values(kind="stable").index[0])
    candidate = 4 if four_ok else (smallest if smallest is not None else minimax)
    return {
        "rule": "Within tolerance of each probe's best mean validation balanced accuracy; prefer the existing four inputs when eligible.",
        "tolerance_pp": tolerance_pp, "four_component_adequate_for_probes": four_ok,
        "smallest_near_best_dimension": smallest,
        "representation_candidate": candidate,
        "both_probes_within_tolerance": bool(accepted.loc[candidate]),
        "four_component_gap_pp": {str(name): float(value) for name, value in gaps.loc[4].items()},
        "quantum_confirmation_required": True,
        "quantum_models_trained": 0,
        "interpretation": "Classical representation screening only. Higher dimensions require a declared quantum encoding adaptation and a separate VQC check.",
    }


def _save_table(path, table):
    temporary = path.with_name(path.name + ".tmp")
    table.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _source_snapshot(root, destination, files):
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for relative in files:
            archive.write(root / relative, relative)


def run_pilot(config=None, *, root=ROOT, download=False, force=False,
              source_archive=None, progress=print):
    config = config or PilotConfig()
    root = Path(root).resolve()
    archive = ensure_archive(root, source_archive=source_archive, download=download)
    selected, folds = prepare_data(archive, config)
    sources = source_files(root)
    identity = {"protocol": PROTOCOL, "config": asdict(config),
                "archive_sha256": MNIST_SHA256, "selected_data": selected.fingerprint(),
                "splits": [fold.fingerprint() for fold in folds], "sources": sources}
    run_id = digest(identity)[:16]
    if force:
        run_id += "_" + uuid.uuid4().hex[:8]
    directory = root / "results/feature_pilot" / run_id
    study_path = directory / "study.json"
    if study_path.exists() and read_json(study_path)["status"] == "complete":
        if progress:
            progress(f"Loading completed feature pilot: {run_id}")
        return load_pilot(root=root, study_path=study_path, config=config)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "run_id": run_id, "identity": identity,
                "config": asdict(config), "runtime": runtime_info(),
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "outer_test_scored": False, "quantum_models_trained": 0,
                "probe_models": ["logistic_C1", "rbf_svm_C1_gamma_scale"]}
    write_json(study_path, manifest)
    _source_snapshot(root, directory / "source.zip", sources)
    write_json(directory / "splits.json", [
        {"fold": index, **{name: getattr(fold, name).sample_ids.tolist()
                           for name in ("train", "validation", "test")}}
        for index, fold in enumerate(folds)])
    rows, variance_rows, diagnostics, split_rows = [], [], [], []
    total = config.n_folds * (len(config.components) + 1) * 2
    done = 0
    with threadpool_limits(limits=config.cpu_threads):
        for fold_index, fold in enumerate(folds):
            for name in ("train", "validation", "test"):
                part = getattr(fold, name)
                split_rows.append({"fold": fold_index, "partition": name,
                                   "n_records": len(part), **{
                                       f"digit_{label}": int((part.labels == label).sum())
                                       for label in (0, 1, 2)}})
            for count in (*config.components, 784):
                representation = "unit_input" if count == 784 else "pca_angles"
                prepared = None
                if count == 784:
                    train_x = unit_inputs(fold.train.images)
                    validation_x = unit_inputs(fold.validation.images)
                    variance = 1.0
                else:
                    prepared = fit_preprocessor(fold.train, count, config.seed)
                    train_x = prepared.transform(fold.train.images)
                    validation_x = prepared.transform(fold.validation.images)
                    variance = float(prepared.pca.explained_variance_ratio_.sum())
                    for component, value in enumerate(prepared.pca.explained_variance_ratio_, 1):
                        variance_rows.append({"fold": fold_index, "n_components": count,
                                              "component": component, "variance_ratio": float(value)})
                    diagnostics.extend({"fold": fold_index, **row} for row in
                        corruption_diagnostics(fold.train, prepared, config.diagnostic_rates,
                                               count, config.seed))
                for name in ("logistic", "rbf_svm"):
                    metadata = {"fold": fold_index, "representation": representation,
                                "n_components": count, "model": name,
                                "n_train": len(fold.train), "n_validation": len(fold.validation),
                                "variance_retained": variance}
                    fit_id = digest({"study": identity, "problem": metadata})
                    fit_path = directory / "fits" / f"fold_{fold_index}" / f"{representation}_{count}" / name
                    row, status = _fit_probe(
                        fit_path, fit_id, build_probe(name, config.seed), train_x, fold.train.labels,
                        validation_x, fold.validation.labels, fold.validation.sample_ids, metadata)
                    rows.append(row)
                    if prepared is not None and not (fit_path / "preprocessing.joblib").exists():
                        joblib.dump(prepared, fit_path / "preprocessing.joblib")
                    done += 1
                    if progress:
                        progress(f"Pilot {done}/{total}: fold {fold_index}, {count} features, {name}: {status}; "
                                 f"validation accuracy={row['validation_accuracy']:.3f}")
    metrics = pd.DataFrame(rows)
    summary = summarize(metrics)
    selection = select_candidate(summary, config.tolerance_pp)
    count_rates = [index / 200 for index in range(11)] + [index / 100 for index in range(6, 11)]
    # Zero-budget and rounded-to-zero conditions are recorded explicitly.
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="This rate rounds down to zero")
        counts, membership = poison_counts(folds, count_rates, config.seed)
    tables = {"metrics": metrics, "summary": summary,
              "explained_variance": pd.DataFrame(variance_rows),
              "corruption_diagnostics": pd.DataFrame(diagnostics),
              "split_counts": pd.DataFrame(split_rows),
              "poisoning_counts": counts, "poison_membership": membership}
    for name, table in tables.items():
        _save_table(directory / f"{name}.csv", table)
    write_json(directory / "selection.json", selection)
    manifest.update(status="complete", completed_utc=datetime.now(timezone.utc).isoformat(),
                    completed_probe_fits=len(rows), selection=selection)
    manifest["checksums"] = {
        path.relative_to(directory).as_posix(): file_hash(path)
        for path in directory.rglob("*")
        if path.is_file() and path != study_path and not path.name.endswith(".tmp")}
    write_json(study_path, manifest)
    write_json(root / "results/feature_pilot/latest.json",
               {"study": study_path.relative_to(root).as_posix()})
    return {"directory": directory, "manifest": manifest, "selection": selection, **tables}


def load_pilot(*, root=ROOT, study_path=None, config=None):
    """Numeric saved review: no data loading, PCA fitting or pickle loading."""
    root = Path(root).resolve()
    if study_path is None:
        pointer = root / "results/feature_pilot/latest.json"
        if not pointer.exists():
            raise FileNotFoundError("No saved feature pilot. Enable RUN_FEATURE_PILOT once.")
        study_path = root / read_json(pointer)["study"]
    study_path = Path(study_path).resolve()
    if not study_path.is_relative_to(root / "results/feature_pilot"):
        raise ValueError("The selected pilot must live in this project's feature_pilot results.")
    manifest = read_json(study_path)
    if manifest["status"] != "complete" or manifest["identity"]["protocol"] != PROTOCOL:
        raise ValueError("This is not a completed compatible feature pilot.")
    if config is not None and digest(manifest["config"]) != digest(asdict(config)):
        raise ValueError("Notebook settings differ from this saved pilot; select its settings or run a new pilot.")
    directory = study_path.parent
    _verify_files(directory, manifest["checksums"])
    tables = {path.stem: pd.read_csv(path) for path in directory.glob("*.csv")}
    return {"directory": directory, "manifest": manifest,
            "selection": read_json(directory / "selection.json"), **tables}


def display_summary(result):
    summary = result["summary"].copy()
    return summary[["representation", "n_components", "model", "n_folds",
                    "variance_retained_mean", "validation_accuracy_mean",
                    "validation_balanced_accuracy_mean", "validation_recall_2_mean"]]


def plot_results(result):
    import matplotlib.pyplot as plt
    summary = result["summary"]
    primary = summary.loc[summary.representation == "pca_angles"]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, group in primary.groupby("model"):
        axes[0].errorbar(group.n_components, 100 * group.validation_balanced_accuracy_mean,
                         yerr=100 * group.validation_balanced_accuracy_fold_sd,
                         marker="o", capsize=3, label=name)
        reference = summary.loc[(summary.representation == "unit_input") & (summary.model == name)]
        axes[0].axhline(100 * reference.validation_balanced_accuracy_mean.iloc[0],
                        linestyle=":", alpha=0.6, label=f"{name}: 784 inputs")
    axes[0].set(ylabel="Validation balanced accuracy (%)",
                title="Classical probes; error bars = fold SD")
    variance = primary.groupby("n_components").variance_retained_mean.mean()
    axes[1].plot(variance.index, 100 * variance.values, marker="o")
    axes[1].set(ylabel="Training variance retained (%)", title="PCA information retention")
    diagnostics = result["corruption_diagnostics"]
    for rate, group in diagnostics.groupby("requested_rate_percent"):
        curve = group.groupby("n_components").mean_projected_energy_fraction.mean()
        axes[2].plot(curve.index, 100 * curve.values, marker="o", label=f"{rate:g}% corruption")
    axes[2].set(ylabel="Corruption energy retained (%)",
                title="Frozen clean PCA; training diagnostic")
    for axis in axes:
        axis.axvline(4, color="gray", linestyle="--", alpha=0.6)
        axis.set_xlabel("PCA components")
        axis.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    figure.tight_layout()
    return figure


def export_figures(result):
    import matplotlib.pyplot as plt
    directory = result["directory"] / "figures"
    directory.mkdir(exist_ok=True)
    figure = plot_results(result)
    figure.savefig(directory / "feature_comparison.png", dpi=180, bbox_inches="tight")
    figure.savefig(directory / "feature_comparison.pdf", bbox_inches="tight")
    plt.close(figure)
    return directory
