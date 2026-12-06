"""Paired poisoning response, without assuming a failure threshold exists."""

import numpy as np
import pandas as pd


def response_tables(tables):
    scores = tables["metrics"]
    kl = tables["retraining"][["condition", "fold", "model", "full_kl_mean", "conditional_kl_mean"]]
    merged = scores.merge(kl, on=["condition", "fold", "model"], how="left", validate="one_to_one")
    measures = ("retained_accuracy", "forget_recall", "forget_confidence", "conditional_kl_mean")
    clean = merged[(merged.attack == "none") & (merged.model == "poisoned_guided")].set_index("fold")
    rows, advantages = [], []
    for _, row in merged[(merged.attack != "none") & (merged.model == "poisoned_guided")].iterrows():
        baseline = clean.loc[row.fold]
        record = {key: row[key] for key in ("condition", "attack", "poison_rate", "fold", "run_id",
                                           "realized_training_fraction", "realized_eligible_fraction")}
        for metric in measures:
            delta = float(row[metric] - baseline[metric])
            record[f"delta_{metric}"] = delta
            record[f"worsening_{metric}"] = -delta if metric == "retained_accuracy" else delta
        rows.append(record)
        uniform = merged[(merged.condition == row.condition) & (merged.fold == row.fold)
                         & (merged.model == "poisoned_uniform")]
        if len(uniform) != 1:
            raise ValueError("Every guided result requires exactly one same-fold uniform baseline.")
        advantages.append({**{key: row[key] for key in ("condition", "attack", "poison_rate", "fold")},
            **{f"guided_minus_uniform_{metric}": float(row[metric]-uniform.iloc[0][metric]) for metric in measures}})
    paired = pd.DataFrame(rows)
    summary = []
    for (attack, rate), group in paired.groupby(["attack", "poison_rate"]):
        for metric in measures:
            values = group[f"worsening_{metric}"]
            summary.append({"attack": attack, "poison_rate": rate, "metric": metric,
                "mean_worsening": float(values.mean()), "fold_sd": float(values.std(ddof=1)),
                "n_folds": len(values), "folds_with_worsening": int((values > 0).sum())})
    return {"paired_changes_from_clean_guided": paired,
            "response_summary": pd.DataFrame(summary), "guided_uniform_differences": pd.DataFrame(advantages)}


def response_figures(tables, response):
    import matplotlib.pyplot as plt
    targets = tables["targets"]
    targets = targets[targets.model == "poisoned_guided"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for attack in ("label_flip", "feature_randomization"):
        selected = targets[targets.attack.isin(["none", attack])]
        stats = selected.groupby("poison_rate").target_0.agg(["mean", "std"])
        axes[0].errorbar(stats.index * 100, stats["mean"], yerr=stats["std"].fillna(0), marker="o", label=attack)
        paired = response["guided_uniform_differences"]
        curve = paired[paired.attack == attack].groupby("poison_rate").guided_minus_uniform_retained_accuracy.agg(["mean", "std"])
        axes[1].errorbar(curve.index * 100, 100 * curve["mean"], yerr=100 * curve["std"].fillna(0), marker="o", label=attack)
    axes[0].axhline(.5, color="gray", linestyle="--", label="Uniform q(0)")
    axes[0].set(ylabel="Guided target q(0)", title="Target response; q(2)=0 in every target")
    axes[1].axhline(0, color="gray", linestyle="--")
    axes[1].set(ylabel="Guided minus uniform (percentage points)", title="Retained-accuracy advantage")
    for axis in axes:
        axis.set_xlabel("Requested eligible-class poisoning (%)")
        axis.legend(fontsize=8)
        axis.grid(alpha=.2)
    figure.tight_layout()
    return {"targets_and_guidance_advantage": figure}
