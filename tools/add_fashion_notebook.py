"""Append Fashion saved review while preserving all existing MNIST notebook cells."""

import json
from pathlib import Path
from textwrap import dedent


def add_fashion_cells(notebook):
    # Stable IDs make updates idempotent without deleting earlier dataset cells.
    notebook["cells"] = [cell for cell in notebook["cells"] if not cell.get("id", "").startswith("fashion-review-")]
    cells = []
    def add(kind, source):
        cell = {"cell_type": kind, "metadata": {}, "source": dedent(source).strip().splitlines(True),
                "id": f"fashion-review-{len(cells):03d}"}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    add("markdown", """
    ## 11. Fashion-MNIST saved results
    ### 11.1 Load the second dataset without replacing MNIST
    Sections 1–10 retain the MNIST analysis. This section reads separately verified
    Fashion-MNIST artifacts: original labels 0/1/6 map to model labels 0/1/2.
    Retain T-shirt/top and Trouser; forget every original Shirt, including relabeled
    Shirts. Attacks are Shirt→T-shirt label flipping and Shirt feature randomization.
    No Fashion model is fitted or simulated during this review. Its actual GPU/Aer
    and partial noisy PyTorch training provenance remains in its saved manifests.
    """)
    add("code", """
    from src.evaluation.fashion_review import load_selected
    from src.evaluation import two_dataset_analysis as datasets

    fashion = load_selected(PROJECT_ROOT, progress=print)
    FASHION_ANALYSIS = PROJECT_ROOT / "results/datasets/fashion_mnist/analysis"
    fashion_results = datasets.fashion_tables(fashion)
    for section, tables in fashion_results.items():
        workflow.save_analysis_tables(tables, FASHION_ANALYSIS / section)
    display(fashion_results["coverage"]["coverage"])
    print("Fashion master:", fashion.master_path)
    print("MNIST master is unchanged:", STATE_PATH)
    """)
    add("markdown", """
    ### 11.2 Class mapping, exact budgets and preprocessing
    These saved diagnostics use clean training data only. Pairwise separation uses
    all six PCA features or encoded angles; the two-component scatter is a preview.
    This geometry does not establish a causal explanation of unlearning outcomes.
    Rate aliases share fits. Read the actual selected-record counts with each rate.
    """)
    add("code", """
    fashion_preparation = fashion.master_path.parent / "preparation"
    fashion_preparation_marker = artifacts.load_json(fashion_preparation / "preparation.json")
    for filename, checksum in fashion_preparation_marker["files"].items():
        if artifacts._file_digest(fashion_preparation / filename) != checksum:
            raise ValueError("Fashion preparation artifact changed: " + filename)
    for name in ("class_mapping", "memberships", "pca_variance", "class_overlap"):
        display(pd.read_csv(fashion_preparation / f"{name}.csv").round(4))
    fashion_budgets = pd.read_csv(fashion_preparation / "poison_budgets.csv")
    display(fashion_budgets.query("fold == 0").round(4))
    """)
    add("code", """
    for name in ("class_overlap", "class_pca_projection", "training_input_changes",
                 "label_flip_shirt_to_tshirt_10pct_examples",
                 "feature_randomization_shirt_10pct_examples"):
        display(Image(filename=str(fashion_preparation / f"{name}.png")))
    print("The six-input circuit in Section 4 is shared by both datasets.")
    """)
    add("markdown", """
    ### 11.3 Retained utility, forgetting and retraining agreement
    The original, guided, uniform and retrained comparisons use each fold's clean
    held-out test records. Low Shirt recall/confidence describes behavioral
    suppression; also inspect retained accuracy and full/conditional retraining KL.
    The three-fold mean and SD are descriptive, with one root seed.
    """)
    add("code", """
    fashion_primary = fashion_results["primary"]
    selected_fashion = fashion_primary["fold_summary"]
    selected_fashion = selected_fashion[selected_fashion.model.isin(roles)
        & selected_fashion.poison_rate.isin([0., .025, .05, .10])]
    display(selected_fashion.round(4))
    workflow.show_and_save_figures(fresh_analysis.comparison_figures(fashion_primary),
                                  FASHION_ANALYSIS / "primary/figures")
    """)
    add("code", """
    fashion_classical = fashion_primary["fold_summary"]
    fashion_classical = fashion_classical[(fashion_classical.attack == "none")
        & (fashion_classical.metric == "accuracy") & fashion_classical.model.isin(classical_roles)]
    print("Clean classical baselines on the same six Fashion PCA features:")
    display(fashion_classical.round(4))
    workflow.show_and_save_figures(datasets.fashion_confusions(fashion, fold=0),
                                  FASHION_ANALYSIS / "primary/confusions")
    """)
    add("markdown", """
    ### 11.4 Targets and changes from clean guided unlearning
    Separate poisoning damage before unlearning from changes during unlearning.
    Compare each poisoned guided fit with its same-fold clean guided baseline and
    matched uniform fit. Do not select a failure threshold from isolated fluctuations.
    """)
    add("code", """
    fashion_response = fashion_results["response"]
    display(fashion_response["response_summary"].round(4))
    display(fashion_primary["targets"].query("model == 'poisoned_guided'").round(4))
    workflow.show_and_save_figures(response_figures(fashion_primary, fashion_response),
                                  FASHION_ANALYSIS / "response/figures")
    """)
    add("markdown", """
    ### 11.5 Completed alpha, lambda and beta ablations
    All 972 nondefault configurations have full model bundles. Reused default and
    uniform results carry no additional statistical weight. Every unique attack
    budget and all three folds are included. Read the paired change from the default
    configuration alongside absolute retained accuracy and forgetting metrics.
    """)
    add("code", """
    fashion_ablations = fashion_results["ablations"]
    display(fashion_ablations["coverage"].groupby("parameter").completed.agg(["sum", "count"]))
    display(fashion_ablations["paired_fold_summary"].round(4))
    workflow.show_and_save_figures(ablation_analysis.comparison_figures(fashion_ablations),
                                  FASHION_ANALYSIS / "ablations/figures")
    """)
    add("markdown", """
    ### 11.6 Completed teacher-component controls
    At 1%, 5% and 10%, replace only the target teacher or only the retained-anchor
    teacher. These 36 controls preserve the poisoned starting weights, membership,
    parent preprocessing and update budget. They diagnose the specified component
    interventions; they do not identify every causal pathway through training.
    """)
    add("code", """
    fashion_mechanisms = fashion_results["mechanisms"]
    display(fashion_mechanisms["teacher_audit"].round(4))
    display(fashion_mechanisms["fold_summary"].round(4))
    workflow.show_and_save_figures(mechanism_figures(fashion_mechanisms),
                                  FASHION_ANALYSIS / "mechanisms/figures")
    """)
    add("markdown", """
    ### 11.7 Noisy training is incomplete
    This download contains six completed clean supervised/retraining noisy fits.
    No noisy unlearning or matched deployment predictions are available yet.
    Their saved metrics below describe those six fits only; the full noisy study
    remains incomplete. Saved review never substitutes noiseless results or trains
    missing models. Preserve the original execution folder to continue training.
    """)
    add("code", """
    display(fashion_results["coverage"]["coverage"])
    display(fashion_results["coverage"]["noisy_completed_metrics"].round(4))
    print("Fashion noisy index (original complete flag preserved):", fashion.noisy_index)
    print("Remaining Fashion noisy fits:", int(fashion.coverage().query(
        "stage.str.startswith('noisy')", engine="python").remaining.sum()))
    """)
    add("markdown", """
    ## 12. Both datasets: results and interpretation
    ### 12.1 Protocol comparison
    Both datasets remain part of the paper. Their class mappings, label-flip
    directions and forget definitions differ: MNIST removes observed-label-2
    records; Fashion removes every original Shirt. Therefore these panels provide
    complementary evidence, not a controlled dataset-only causal comparison.
    Keep dataset identities in all tables and do not pool their fold observations.
    """)
    add("code", """
    combined_results = datasets.comparison_tables(primary_tables, fashion_primary)
    COMPARISON_ANALYSIS = PROJECT_ROOT / "results/datasets/comparison/analysis"
    workflow.save_analysis_tables(combined_results, COMPARISON_ANALYSIS)
    display(combined_results["protocols"])
    display(combined_results["selected_rates"].round(4))
    """)
    add("markdown", """
    ### 12.2 Compare the observed response within each dataset
    Inspect retained accuracy, forgotten recall/confidence, targets and retraining
    agreement together. A difference between datasets can reflect their data
    geometry and their protocol differences. Report favorable, adverse and
    inconclusive effects with their actual completed coverage.
    """)
    add("code", """
    workflow.show_and_save_figures(datasets.comparison_figures(combined_results),
                                  COMPARISON_ANALYSIS / "figures")
    print("MNIST analysis remains at:", ANALYSIS_DIRECTORY)
    print("Fashion-MNIST tables and figures:", FASHION_ANALYSIS)
    print("Separate-dataset comparison:", COMPARISON_ANALYSIS)
    """)
    notebook["cells"].extend(cells)
    header = notebook["cells"][0]
    source = "".join(header["source"])
    addition = "\n\nMNIST remains in Sections 1–10. Fashion-MNIST saved results are in Section 11;\nSection 12 compares the separately identified datasets.\n"
    if "Fashion-MNIST saved results are in Section 11" not in source:
        header["source"] = (source.rstrip() + addition).splitlines(True)
    return notebook


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "main_project.ipynb"
    notebook = json.loads(target.read_text(encoding="utf-8"))
    add_fashion_cells(notebook)
    target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Preserved MNIST cells; appended Fashion saved review:", len(notebook["cells"]))
