"""Registered fresh low-budget poisoning study; no imported model checkpoints."""

from copy import copy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import artifacts
from src.config import (BackendConfig, CircuitConfig, DataConfig, ExperimentConfig,
                        TrainingConfig, UnlearningConfig)
from src.data.dataset import (DatasetSplits, balanced_subset, load_mnist, make_cv_splits)
from src.data.feature_randomization import feature_variant
from src.ablations import DEFAULTS, SWEEPS


@dataclass(frozen=True)
class StudyProtocol:
    label: str = "poisoning_mechanisms_six_input_v1"
    seed: int = 6304
    per_class: int = 333
    n_folds: int = 3
    n_features: int = 6
    validation_fraction: float = 0.2
    requested_percent: tuple[float, ...] = (
        0., .5, 1., 1.5, 2., 2.5, 3., 3.5, 4., 4.5, 5., 6., 7., 8., 9., 10.)
    ablation_scope: str = "all_unique_primary_conditions"
    mechanism_rates: tuple[float, ...] = (.01, .05, .10)
    supervised_steps: int = 300
    unlearning_steps: int = 100
    batch_size: int = 10

    def __post_init__(self):
        if self.seed != 6304 or self.n_features != 6 or self.n_folds != 3:
            raise ValueError("The fresh protocol uses seed 6304, six inputs and three folds.")
        if self.per_class < 30 or self.supervised_steps < 1 or self.unlearning_steps < 1:
            raise ValueError("Invalid data/training budget.")
        if (tuple(sorted(set(self.requested_percent))) != self.requested_percent
                or self.requested_percent[0] != 0 or self.requested_percent[-1] > 10):
            raise ValueError("Use ordered unique requested budgets from zero through at most 10%.")
        if self.ablation_scope != "all_unique_primary_conditions":
            raise ValueError("OFAT ablations cover every unique primary condition and fold.")
        if any(100 * rate not in self.requested_percent for rate in self.mechanism_rates):
            raise ValueError("Every mechanism-control budget must exist in the main curve.")

    @property
    def folds(self):
        return tuple(range(self.n_folds))

    @property
    def rates(self):
        # Below one record, a condition is a clean alias, not another training run.
        smallest_train_class = int(self.per_class * (1 - 1 / self.n_folds) *
                                   (1 - self.validation_fraction))
        return tuple(percent / 100 for percent in self.requested_percent
                     if percent > 0 and int(np.floor(percent / 100 * smallest_train_class)) > 0)

    def base_config(self):
        return ExperimentConfig(seed=self.seed,
            data=DataConfig(train_per_class=self.per_class, test_per_class=None,
                split_strategy="stratified_kfold", n_folds=self.n_folds,
                validation_fraction=self.validation_fraction, seed=self.seed),
            circuit=CircuitConfig(n_features=self.n_features, reuploads=2, ansatz_reps=3),
            backend=BackendConfig(shots=None, method="statevector", device="auto",
                circuit_batch_size=2048, max_memory_mb=3072, max_parallel_threads=2),
            training=TrainingConfig(steps=self.supervised_steps, batch_size=self.batch_size),
            unlearning=UnlearningConfig(training=TrainingConfig(
                steps=self.unlearning_steps, batch_size=self.batch_size)),
            classical_baselines=True)


def prepare_new_splits(root, protocol=None, *, download=False, persist=True):
    """Use disjoint development/confirmation records and durable exact memberships."""
    root, protocol = Path(root).resolve(), protocol or StudyProtocol()
    exclusion_file = root / "data/development_exclusions.json"
    exclusion = artifacts.load_json(exclusion_file)
    excluded = set(exclusion["sample_ids"])
    raw, _ = load_mnist(root / "data/raw", download=download)
    identity = {"seed": protocol.seed, "per_class": protocol.per_class,
                "n_folds": protocol.n_folds, "validation_fraction": protocol.validation_fraction,
                "excluded_ids_sha256": artifacts.fingerprint(sorted(excluded))}
    path = root / "data/splits" / f"new_membership_{artifacts.fingerprint(identity)[:16]}.json"
    if path.exists():
        saved = artifacts.load_json(path)
        if saved["identity"] != artifacts.json_value(identity):
            raise ValueError("New-study split identity changed.")
        lookup = {str(value): index for index, value in enumerate(raw.sample_ids)}
        folds = {}
        for fold, parts in saved["folds"].items():
            datasets = {name: raw.subset(np.array([lookup[value] for value in entries["ids"]]))
                        for name, entries in parts.items() if name != "fingerprint"}
            for name, dataset in datasets.items():
                np.testing.assert_array_equal(dataset.labels, parts[name]["labels"])
            split = DatasetSplits(**datasets)
            if split.fingerprint() != parts["fingerprint"]:
                raise ValueError("Recorded new-study images/split fingerprint changed.")
            folds[int(fold)] = split
    else:
        eligible = raw.subset(np.flatnonzero(~np.isin(raw.sample_ids, list(excluded))))
        pool = balanced_subset(eligible, protocol.per_class, protocol.seed)
        folds = dict(enumerate(make_cv_splits(pool, protocol.n_folds,
                     protocol.validation_fraction, protocol.seed)))
        payload = {"identity": identity, "folds": {str(index): {
            "fingerprint": split.fingerprint(), **{name: {
                "ids": getattr(split, name).sample_ids,
                "labels": getattr(split, name).labels}
                for name in ("train", "validation", "test")}}
            for index, split in folds.items()}}
        if persist:
            artifacts.save_json(path, payload)
    for split in folds.values():
        for name in ("train", "validation", "test"):
            if set(getattr(split, name).sample_ids) & excluded:
                raise ValueError("A development record entered the new study.")
    return folds


def rate_table(splits, protocol=None):
    protocol = protocol or StudyProtocol()
    rows = []
    for fold, split in splits.items():
        for attack, digit in (("label_flip", 0), ("feature_randomization", 2)):
            eligible = int((split.train.labels == digit).sum())
            # Prefer an integer-labelled point as the display name of an alias.
            canonical = {}
            for percent in sorted(protocol.requested_percent, key=lambda value: (value % 1 != 0, value)):
                count = int(np.floor(percent / 100 * eligible))
                canonical.setdefault(count, percent)
            for percent in protocol.requested_percent:
                count = int(np.floor(percent / 100 * eligible))
                canonical_name = "clean" if count == 0 else f"{attack}_{canonical[count]:g}pct"
                rows.append({"fold": fold, "attack": attack, "requested_percent": percent,
                    "eligible_count": eligible, "n_training": len(split.train),
                    "poisoned_count": count, "eligible_realized_percent": 100 * count / eligible,
                    "whole_training_percent": 100 * count / len(split.train),
                    "canonical_condition": canonical_name,
                    "alias": count == 0 or percent != canonical[count]})
    return pd.DataFrame(rows)


def unique_condition_view(study):
    """Reuse identical record-level fits without treating rate aliases as new evidence."""
    view = copy(study)
    selected, seen = {}, set()
    def priority(item):
        config = item[1]["config"]
        rate = 100 * config["poison"]["rate"]
        return (config["data"]["fold"], rate % 1 != 0, rate, item[0])
    for key, condition in sorted(study.conditions.items(), key=priority):
        case = "clean" if condition["config"]["poison"]["kind"] == "none" else "poisoned"
        identity = (condition["config"]["data"]["fold"],
                    condition["models"][case]["path"],
                    condition["models"][f"retrained_{case}"]["path"])
        if identity not in seen:
            selected[key] = condition
            seen.add(identity)
    view.conditions = selected
    return view


def execution_plan(splits, protocol=None):
    protocol = protocol or StudyProtocol()
    budgets = rate_table(splits, protocol)
    rows = []
    for fold, group in budgets.groupby("fold"):
        label = group[group.attack == "label_flip"].poisoned_count.nunique() - 1
        feature = group[group.attack == "feature_randomization"].poisoned_count.nunique() - 1
        originals = 1 + label + feature
        supervised = originals + 1 + label
        unlearned = 2 * originals
        for backend in ("noiseless_aer", "noisy_pytorch"):
            rows.extend([
                {"fold": fold, "stage": backend, "role": "supervised", "fits": supervised,
                 "updates": protocol.supervised_steps},
                {"fold": fold, "stage": backend, "role": "guided_uniform", "fits": unlearned,
                 "updates": protocol.unlearning_steps}])
        variants = sum(value != DEFAULTS[parameter]
                       for parameter, values in SWEEPS.items() for value in values)
        rows.append({"fold": fold, "stage": "ofat_aer", "role": "guided",
                     "fits": originals * variants, "updates": protocol.unlearning_steps})
        rows.append({"fold": fold, "stage": "mechanism_aer", "role": "target_only_anchor_only",
                     "fits": 2 * 2 * len(protocol.mechanism_rates), "updates": protocol.unlearning_steps})
    return pd.DataFrame(rows)
