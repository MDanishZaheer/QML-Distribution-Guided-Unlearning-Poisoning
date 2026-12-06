"""Controlled teacher interventions to investigate the existing unlearning method.

Only q or the anchor soft predictions are replaced. Every intervention keeps
the poisoned starting weights, parent representation, memberships, optimizer,
original-weight penalty and update budget fixed. Clean teachers are diagnostic
references, not information available to an attacker or a proposed new method.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event, Lock
from time import perf_counter
import shutil

import numpy as np
import pandas as pd

from src import artifacts
from src.ablations import execution_environment
from src.checkpoints import CheckpointSession
from src.checkpoint_storage import CheckpointMirror
from src.evaluation.metrics import classification_metrics, compare_to_retraining
from src.models.parallel_aer import AerBatchService
from src.unlearning.methods import unlearn
from src.unlearning.targets import make_forget_target


CONTROLS = ("clean_target_only", "clean_anchors_only")


def control_references(references, clean_calibration, clean_anchors, intervention):
    if intervention == "clean_target_only":
        return replace(references, calibration_probabilities=np.asarray(clean_calibration).copy())
    if intervention == "clean_anchors_only":
        return replace(references, anchor_probabilities=np.asarray(clean_anchors).copy())
    raise ValueError("Unknown diagnostic teacher intervention.")


def _fit_control(problem, references, intervention, clean, service, session, lock,
                 root, common, cancellation):
    identity = {**common, "stage": "teacher_intervention", "config": problem.config.to_dict(),
        "parent_run": problem.parent["path"].name, "reference_run": problem.retrained["path"].name,
        "clean_teacher": clean["path"].name, "intervention": intervention,
        "frozen_references": artifacts.fingerprint(asdict(references)),
        "parent_artifacts": problem.parent["manifest"]["artifact_sha256"]}
    with lock:
        path, cached = session.open(root / "results/runs/mechanisms", identity,
            allow_execution=True, slot={"problem": problem.key, "intervention": intervention})
    if cached is not None:
        return cached, "loaded"
    resumed = (path / "checkpoints/model.resume.json").exists()
    try:
        artifacts.save_source_snapshot(path / "source.zip")
        artifacts.save_json(path / "training_references.json", {
            "references": asdict(references), "intervention": intervention,
            "clean_teacher": clean["path"].name,
            "membership_policy": "exact parent forget/anchor/calibration IDs; only one soft-reference component replaced"})
        model = service.model(problem.config.seed)
        mirror = CheckpointMirror(path / "checkpoints/model.resume.json")
        def callback(row):
            if row["step"] == 0:
                mirror.flush_now()
            if cancellation.is_set():
                raise InterruptedError("Mechanism study stopped at a committed optimizer update.")
            if mirror.error is not None:
                raise RuntimeError("Durable checkpoint backup failed.") from mirror.error
        with mirror as checkpoint:
            result, target = unlearn(model, problem.arrays["train"], references,
                problem.config.unlearning, "guided", problem.config.seed + 2000,
                checkpoint_path=checkpoint, callback=callback)
        predictions = model.predict_proba(problem.arrays["test"], result.weights)
        labels = problem.parent["predictions"]["test_labels"]
        scores = classification_metrics(labels, predictions)
        comparison = compare_to_retraining(labels,
            problem.retrained["predictions"]["model__test"], predictions)
        artifacts.save_json(path / "metrics.json", {"models": {"model": scores},
            "target": target, "retraining_comparison": comparison,
            "intervention": intervention, "reference_audit": problem.baseline["metrics"]["reference_audit"]})
        artifacts.save_arrays(path / "weights.npz", model=result.weights)
        artifacts.save_arrays(path / "predictions.npz", model__test=predictions,
            test_labels=labels, test_sample_ids=problem.parent["predictions"]["test_sample_ids"])
        artifacts.save_arrays(path / "references.npz", **asdict(references), target=target)
        artifacts.save_training_result(path, "model", result)
        result.history.assign(model="model").to_csv(path / "history.csv", index=False)
        for filename in ("preprocessing.joblib", "preprocessing.json"):
            shutil.copyfile(problem.parent["path"] / filename, path / filename)
        artifacts.save_json(path / "resources.json", {**model.metadata(),
            "training_seconds": float(result.history.elapsed_seconds.max()),
            "representation_refitted": False, "diagnostic_only": True})
        artifacts.finish_run(path, "complete")
    except BaseException as error:
        artifacts.finish_run(path, "failed", error=f"{type(error).__name__}: {error}")
        raise
    return artifacts.load_run(path), "resumed" if resumed else "trained"


def run_mechanism_study(study, problems, execution, *, progress=print):
    problems = [problem for problem in problems if problem.name != "clean"]
    root = study.root
    common = {"code_fingerprint": artifacts.source_fingerprint(root),
              "environment": execution_environment(), "execution": asdict(execution),
              "original_report": study.report_path.relative_to(root).as_posix()}
    protocol = {**common, "problems": [p.key for p in problems], "controls": CONTROLS,
                "parents": [p.parent["path"].name for p in problems]}
    directory = root / "results/mechanisms" / artifacts.fingerprint(protocol)[:16]
    index_file = directory / "study.json"
    if index_file.exists() and artifacts.load_json(index_file)["complete"]:
        return index_file
    index = {"protocol": protocol, "complete": False, "records": [], "audits": []}
    artifacts.save_json(index_file, index)
    cancellation, lock, session = Event(), Lock(), CheckpointSession()
    with AerBatchService(problems[0].config.circuit, problems[0].config.backend, execution) as service:
        prepared = []
        for problem in problems:
            clean = study.conditions[f"fold_{problem.fold}_clean"]["models"]["clean"]
            clean_arrays = artifacts.load_arrays(clean["path"] / "features.npz")
            np.testing.assert_array_equal(clean_arrays["train_ids"], problem.arrays["train_ids"])
            refs = problem.references
            model = service.model(problem.config.seed)
            clean_calibration = model.predict_proba(clean_arrays["train"][refs.calibration_indices],
                                                    clean["weights"]["model"])
            clean_anchors = model.predict_proba(clean_arrays["train"][refs.anchor_indices],
                                                clean["weights"]["model"])
            q = make_forget_target(refs.calibration_probabilities)
            clean_q = make_forget_target(clean_calibration)
            anchor_kl = np.sum(refs.anchor_probabilities * np.log(
                np.clip(refs.anchor_probabilities, 1e-15, 1) / np.clip(clean_anchors, 1e-15, 1)), axis=1)
            index["audits"].append({"problem": problem.key, "fold": problem.fold,
                "condition": problem.name, "target_l1_shift": float(np.abs(q - clean_q).sum()),
                "mean_anchor_kl_to_clean_teacher": float(anchor_kl.mean()),
                "forgotten_true_zeros": int((clean_arrays["train_labels"][refs.forget_indices] == 0).sum()),
                "n_forget": len(refs.forget_indices), "n_anchors": len(refs.anchor_indices),
                "n_calibration": len(refs.calibration_indices),
                **{f"normal_q_{k}": float(value) for k, value in enumerate(q)},
                **{f"clean_teacher_q_{k}": float(value) for k, value in enumerate(clean_q)}})
            for method, run in (("guided", problem.baseline), ("uniform", problem.uniform)):
                index["records"].append({"problem": problem.key, "fold": problem.fold,
                    "condition": problem.name, "method": method, "status": "reused_new_study_baseline",
                    "run": run["path"].relative_to(root).as_posix()})
            for intervention in CONTROLS:
                prepared.append((problem, control_references(refs, clean_calibration,
                                  clean_anchors, intervention), intervention, clean))
        artifacts.save_json(index_file, index)
        prepared.sort(key=lambda row: (row[2], row[0].name, row[0].fold))
        with ThreadPoolExecutor(max_workers=execution.workers) as pool:
            futures = {pool.submit(_fit_control, *item, service, session, lock, root,
                                   common, cancellation): item for item in prepared}
            try:
                for future in as_completed(futures):
                    problem, _, intervention, _ = futures[future]
                    run, status = future.result()
                    index["records"].append({"problem": problem.key, "fold": problem.fold,
                        "condition": problem.name, "method": intervention, "status": status,
                        "run": run["path"].relative_to(root).as_posix()})
                    artifacts.save_json(index_file, index)
                    if progress:
                        progress(f"Mechanism controls {sum(r['method'] in CONTROLS for r in index['records'])}/{len(prepared)}")
            except BaseException:
                cancellation.set()
                for future in futures:
                    future.cancel()
                raise
        index["complete"] = True
        artifacts.save_json(index_file, index)
    return index_file


def mechanism_tables(index_file, root):
    root = Path(root).resolve()
    index = artifacts.load_json(index_file)
    rows = []
    for record in index["records"]:
        run = artifacts.load_run(root / record["run"])
        metrics = run["metrics"]
        scores = metrics["models"]["model"]
        rows.append({**record, **{name: scores[name] for name in
            ("retained_accuracy", "forget_recall", "forget_confidence")},
            **metrics["retraining_comparison"],
            **{f"target_{k}": value for k, value in enumerate(metrics["target"])}})
    frame = pd.DataFrame(rows)
    means = frame.groupby(["condition", "method"], as_index=False)[[
        "retained_accuracy", "forget_recall", "forget_confidence", "conditional_kl_mean"]].mean()
    return {"summary": frame, "fold_summary": means, "teacher_audit": pd.DataFrame(index["audits"])}


def mechanism_figures(tables):
    import matplotlib.pyplot as plt
    frame = tables["summary"]
    conditions = sorted(frame.condition.unique())
    figure, axes = plt.subplots(len(conditions), 2, figsize=(11, 3.2 * len(conditions)), squeeze=False)
    order = ["guided", "uniform", *CONTROLS]
    for row, condition in enumerate(conditions):
        for column, metric in enumerate(("retained_accuracy", "forget_recall")):
            selected = frame[frame.condition == condition].groupby("method")[metric].agg(["mean", "std"]).reindex(order)
            axes[row, column].bar(range(len(order)), selected["mean"],
                                  yerr=selected["std"].fillna(0), capsize=3)
            axes[row, column].set(xticks=range(len(order)), xticklabels=[
                "Guided", "Uniform", "Clean q only", "Clean anchors only"],
                title=f"{condition}: {metric.replace('_', ' ')}", ylim=(0, 1))
    figure.suptitle("Teacher interventions; same poisoned starting point and memberships; descriptive fold SD")
    figure.tight_layout(rect=(0, 0, 1, .97))
    return {"teacher_interventions": figure}
