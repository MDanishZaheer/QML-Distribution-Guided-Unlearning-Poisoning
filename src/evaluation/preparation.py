"""Save training-only preparation diagnostics for later simulation-free review."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src import artifacts
from src.data.feature_randomization import feature_variant
from src.evaluation.fresh_analysis import (diagnostic_figure, input_diagnostics,
                                            plot_feature_examples)
from src.fresh_study import condition_configs
from src.study_protocol import execution_plan, rate_table


def prepare_outputs(splits, protocol, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / "preparation.json"
    if marker.exists():
        return load_outputs(destination)
    counts = []
    for fold, split in splits.items():
        for part in ("train", "validation", "test"):
            data = getattr(split, part)
            counts.append({"fold": fold, "part": part, "total": len(data),
                **{f"digit_{digit}": int((data.labels == digit).sum()) for digit in range(3)}})
    configs = condition_configs(protocol.base_config(), protocol.folds, protocol.rates)
    diagnostics, processors = input_diagnostics(configs, splits)
    variance = pd.DataFrame([{"fold": fold, "component": number + 1,
        "explained_variance": value, "cumulative_variance": processor.pca.explained_variance_ratio_[:number+1].sum()}
        for fold, processor in processors.items()
        for number, value in enumerate(processor.pca.explained_variance_ratio_)])
    tables = {"memberships": pd.DataFrame(counts), "poison_budgets": rate_table(splits, protocol),
        "fit_plan": execution_plan(splits, protocol), "input_diagnostics": diagnostics,
        "pca_variance": variance}
    files = {}
    for name, table in tables.items():
        path = destination / f"{name}.csv"
        table.to_csv(path, index=False)
        files[path.name] = artifacts._file_digest(path)
    figures = {"training_input_changes": diagnostic_figure(diagnostics)}
    for attack in ("label_flip", "feature_randomization"):
        name = f"{attack}_10pct"
        variant = feature_variant(splits[0].train, configs[0, name].poison)
        figures[name + "_examples"] = plot_feature_examples(variant)
    for name, figure in figures.items():
        path = destination / f"{name}.png"
        figure.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(figure)
        files[path.name] = artifacts._file_digest(path)
    artifacts.save_json(marker, {"description": "Training-only preprocessing diagnostics, not trained-model findings.",
        "files": files})
    return load_outputs(destination)


def load_outputs(destination):
    destination = Path(destination)
    marker = artifacts.load_json(destination / "preparation.json")
    tables, images = {}, {}
    for name, checksum in marker["files"].items():
        path = destination / name
        if artifacts._file_digest(path) != checksum:
            raise ValueError(f"Preparation output checksum mismatch: {name}")
        if path.suffix == ".csv":
            tables[path.stem] = pd.read_csv(path)
        elif path.suffix == ".png":
            images[path.stem] = path
    return tables, images
