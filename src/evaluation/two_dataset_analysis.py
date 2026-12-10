"""Saved-prediction tables for two datasets; never pool distinct forget protocols."""

from unittest.mock import patch

import matplotlib.pyplot as plt
import pandas as pd

from src import artifacts, ablations, mechanism_study
from src.evaluation import ablation_analysis, fresh_analysis
from src.evaluation.response_analysis import response_tables


def fashion_tables(review):
    primary = fresh_analysis.study_tables(review.unique())
    with patch.object(ablations, "load_run", lambda path: review.run(path.relative_to(review.root).as_posix())):
        _, parameters = ablation_analysis.study_tables(review.ablation_index, review.root)
    # The mechanism loader receives only paths already verified by FashionReview.
    index = artifacts.load_json(review.mechanism_index)
    rows = []
    for record in index["records"]:
        run = review.run(record["run"])
        metrics = run["metrics"]
        rows.append({**record, **{name: metrics["models"]["model"][name] for name in
            ("retained_accuracy", "forget_recall", "forget_confidence")},
            **metrics["retraining_comparison"],
            **{f"target_{k}": value for k, value in enumerate(metrics["target"])}})
    mechanisms = pd.DataFrame(rows)
    means = mechanisms.groupby(["condition", "method"], as_index=False)[[
        "retained_accuracy", "forget_recall", "forget_confidence", "conditional_kl_mean"]].mean()
    noisy = []
    for original_id, run in review.noisy_runs.items():
        noisy.append({"dataset": "fashion_mnist", "original_run_id": original_id,
            "run_id": run["path"].name, "fold": run["config"]["data"]["fold"],
            "training_engine": run["manifest"]["identity"]["execution"]["engine"],
            "scope": "completed clean supervised/retraining fit; noisy unlearning pending",
            **{key: value for key, value in run["metrics"]["models"]["model"].items()
               if not isinstance(value, (dict, list))}})
    return {"primary": primary, "response": response_tables(primary), "ablations": parameters,
            "mechanisms": {"summary": mechanisms, "fold_summary": means,
                           "teacher_audit": pd.DataFrame(index["audits"])},
            "coverage": {"coverage": review.coverage(), "noisy_completed_metrics": pd.DataFrame(noisy)}}


def protocol_comparison():
    return pd.DataFrame([
        {"dataset": "MNIST", "original_classes": "0, 1, 2", "retain": "0, 1", "forget": "observed label 2",
         "label_flip": "0 to 2", "randomization": "original class 2", "images": 999,
         "folds": 3, "PCA_features": 6, "qubits": 6, "seed": 6304},
        {"dataset": "Fashion-MNIST", "original_classes": "0, 1, 6", "retain": "T-shirt/top, Trouser",
         "forget": "all original Shirts (6)", "label_flip": "Shirt (6) to T-shirt/top (0)",
         "randomization": "original Shirt (6)", "images": 999, "folds": 3,
         "PCA_features": 6, "qubits": 6, "seed": 6304}])


def comparison_tables(mnist, fashion):
    frames = [table.assign(dataset=name) for name, table in
              (("MNIST", mnist["fold_summary"]), ("Fashion-MNIST", fashion["fold_summary"]))]
    summary = pd.concat(frames, ignore_index=True)
    roles = ["poisoned", "poisoned_guided", "poisoned_uniform", "retrained_poisoned"]
    metrics = ["retained_accuracy", "forget_recall", "forget_confidence", "conditional_kl_mean"]
    summary = summary[summary.model.isin(roles) & summary.metric.isin(metrics)].copy()
    return {"protocols": protocol_comparison(), "fold_summary": summary,
            "selected_rates": summary[summary.poison_rate.isin([0., .025, .05, .10])].copy()}


def comparison_figures(tables):
    frame = tables["fold_summary"]
    figures = {}
    names = {"poisoned": "Original", "poisoned_guided": "Guided", "poisoned_uniform": "Uniform",
             "retrained_poisoned": "Retrained"}
    for metric in ("retained_accuracy", "forget_recall", "forget_confidence", "conditional_kl_mean"):
        figure, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
        for row, dataset in enumerate(("MNIST", "Fashion-MNIST")):
            for column, attack in enumerate(("label_flip", "feature_randomization")):
                selected = frame[(frame.dataset == dataset) & (frame.metric == metric)
                                 & frame.attack.isin(["none", attack])]
                for role, label in names.items():
                    values = selected[selected.model == role].sort_values("poison_rate")
                    axes[row, column].errorbar(values.poison_rate * 100, values["mean"],
                        yerr=values.fold_sd.fillna(0), marker="o", capsize=2, label=label)
                axes[row, column].set(title=dataset + ": " + attack.replace("_", " "),
                    xlabel="Eligible-class poisoning (%)", ylabel=metric.replace("_", " "))
                axes[row, column].legend(fontsize=8)
                axes[row, column].grid(alpha=.2)
        figure.suptitle("Separate dataset protocols; fold mean and descriptive SD; no pooled causal comparison")
        figures["two_datasets_" + metric] = figure
    return figures


def fashion_confusions(review, fold=0):
    """Selected-fold errors from saved counts; aggregate evidence stays in fold tables."""
    from sklearn.metrics import ConfusionMatrixDisplay
    import numpy as np
    figures = {}
    for key, condition in review.unique().conditions.items():
        config = condition["config"]
        if config["data"]["fold"] != fold or config["poison"]["rate"] not in (0., .1):
            continue
        runs = {"Original": condition["models"]["poisoned"],
                "Guided": condition["unlearned"]["poisoned_guided"],
                "Uniform": condition["unlearned"]["poisoned_uniform"],
                "Retrained": condition["models"]["retrained_poisoned"]}
        figure, axes = plt.subplots(1, 4, figsize=(14, 3.8), layout="constrained")
        for axis, (role, run) in zip(axes, runs.items()):
            matrix = np.asarray(run["metrics"]["models"]["model"]["confusion_matrix"])
            ConfusionMatrixDisplay(matrix, display_labels=["T-shirt", "Trouser", "Shirt"]).plot(
                ax=axis, colorbar=False, xticks_rotation=30)
            axis.set_title(role)
        figure.suptitle("Fashion-MNIST: " + key.replace("_", " ") + "; clean test counts")
        figures[key + "_confusions"] = figure
    return figures
