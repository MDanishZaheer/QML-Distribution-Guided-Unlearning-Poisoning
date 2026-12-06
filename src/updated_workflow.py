"""Single-notebook orchestration for the new six-input research study."""

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import os

import pandas as pd

from src import artifacts
from src.ablations import ablation_execution, execution_environment, run_study
from src.fresh_study import FreshStudy, run_fresh_study
from src.mechanism_study import run_mechanism_study
from src.models.noise import NoiseExecution, NoiseSetting
from src.noise_study import load_noise_inputs, run_noise_study
from src.noisy_training import (load_training_problems, noisy_training_execution,
                                run_noisy_training)
from src.study_protocol import StudyProtocol, unique_condition_view
from tools.runtime_progress import training_progress
from tools.torch_noisy_service import TorchProcess, torch_training_backend


def open_study(root, protocol=None, *, saved_only=False, force_new_attempt=False):
    root, protocol = Path(root).resolve(), protocol or StudyProtocol()
    latest = root / "results/updated_studies/latest.json"
    if saved_only:
        if force_new_attempt:
            raise ValueError("A saved review cannot create a fresh attempt.")
        if not latest.exists():
            raise FileNotFoundError("The selected study's saved index is missing. Restore its results/ and data/ "
                                    "under the original project-relative paths before saved review. "
                                    "No training or replacement prediction was started.")
        path = (root / artifacts.load_json(latest)["study"]).resolve()
        if not path.is_relative_to(root / "results/updated_studies"):
            raise ValueError("Study pointer leaves the updated-study namespace.")
        state = artifacts.load_json(path)
        if artifacts.fingerprint(state["protocol"]) != artifacts.fingerprint(asdict(protocol)):
            raise ValueError("Saved study settings differ from the selected fresh protocol.")
        return path, state
    identity = {"protocol": asdict(protocol), "source": artifacts.source_fingerprint(root),
                "development_exclusions": artifacts._file_digest(root / "data/development_exclusions.json")}
    if not force_new_attempt and latest.exists():
        previous = (root / artifacts.load_json(latest)["study"]).resolve()
        if not previous.is_relative_to(root / "results/updated_studies"):
            raise ValueError("Study pointer leaves the updated-study namespace.")
        previous_state = artifacts.load_json(previous)
        if artifacts.fingerprint(previous_state["protocol"]) != artifacts.fingerprint(previous_state["identity"]["protocol"]):
            raise ValueError("Saved study protocol/identity disagree; no replacement study was created.")
        scientific_identity = {key: value for key, value in previous_state["identity"].items()
                               if key != "new_attempt"}
        if scientific_identity == artifacts.json_value(identity):
            return previous, previous_state
        changed = [key for key, value in artifacts.json_value(identity).items()
                   if scientific_identity.get(key) != value]
        raise ValueError("Resume safety check: existing study differs in " + ", ".join(changed) +
                         ". Restore the original files/settings to continue. "
                         "No new study or replacement training was started. "
                         "FORCE_NEW_STUDY=True is only for an intentional separate experiment.")
    if not force_new_attempt and (any((root / "results/updated_studies").glob("*/study.json"))
                                  or (root / "results/runs").is_dir()):
        raise FileNotFoundError("Existing study found but latest.json is missing. Restore its study pointer; "
                                "automatic fresh training is blocked to protect previous progress.")
    if force_new_attempt:
        identity["new_attempt"] = uuid4().hex
    identifier = artifacts.fingerprint(identity)[:16]
    path = root / "results/updated_studies" / identifier / "study.json"
    if path.exists():
        state = artifacts.load_json(path)
        if state["identity"] != artifacts.json_value(identity):
            raise ValueError("Updated-study identity conflict.")
    else:
        state = {"identity": identity, "protocol": asdict(protocol), "stages": {},
                 "phase_execution": {}, "run_label": protocol.label + "_" + identifier,
                 "historical_weight_imports": False}
        artifacts.save_json(path, state)
    artifacts.save_json(latest, {"study": path.relative_to(root).as_posix()})
    return path, state


def stage_index(root, state, stage):
    relative = state["stages"].get(stage)
    if relative is None:
        return None
    path = (Path(root).resolve() / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()) or not path.is_file():
        raise ValueError(f"Missing/unsafe saved stage: {stage}")
    record = artifacts.load_json(path)
    if not record.get("complete", False):
        return None
    return path


def record_review(root, state_path, state):
    """Record this machine's review without changing any model training identity."""
    root, state_path = Path(root).resolve(), Path(state_path).resolve()
    if not state_path.is_relative_to(root / "results/updated_studies"):
        raise ValueError("The reviewed study must be inside this project.")
    identity = {"study": state_path.relative_to(root).as_posix(),
                "study_sha256": artifacts._file_digest(state_path),
                "review_source": artifacts.source_fingerprint(root),
                "review_environment": artifacts.environment_info()}
    path = root / "results/reviews" / artifacts.fingerprint(identity)[:16] / "review.json"
    artifacts.save_json(path, {**identity, "reviewed_utc": datetime.now(timezone.utc).isoformat(),
        "record_role": "saved numeric artifact review; no research fitting or simulation",
        "study_training_source": state["identity"]["source"],
        "training_provenance": "Unchanged in original model manifests and source archives.",
        "training_performed": False, "predictions_generated": False})
    return path


def resume_check(root, state, enabled_stages=None):
    """Read five linked stage indexes, not the model/prediction tree."""
    enabled_stages = enabled_stages or {}
    rows, current = [], None
    for stage in ("primary", "ablations", "mechanisms", "noisy_training", "fixed_noise"):
        index = stage_index(root, state, stage)
        pinned = state["phase_execution"].get(stage)
        if index is not None:
            status, action = "complete", "Load saved stage; no model training"
        elif pinned is not None:
            status, action = "unfinished", "Verify/reuse completed models; fit remaining models"
            if enabled_stages.get(stage, False):
                if current is None:
                    current = {"source": artifacts.source_fingerprint(), "environment": execution_environment()}
                if any(pinned[key] != artifacts.json_value(value) for key, value in current.items()):
                    raise ValueError(f"Resume safety check: {stage} source/environment changed. "
                                     "Restore its original packages/source/device before continuing; "
                                     "saved results were kept and no replacement training started.")
        else:
            status, action = "not started", "Train only when this stage is enabled"
        rows.append({"stage": stage, "status": status,
                     "enabled": bool(enabled_stages.get(stage, False)), "resume_action": action,
                     "index": None if index is None else index.relative_to(Path(root).resolve()).as_posix()})
    return pd.DataFrame(rows)


def _pin_phase(path, state, stage, execution):
    identity = {"source": artifacts.source_fingerprint(), "environment": execution_environment(),
                "execution": asdict(execution)}
    previous = state["phase_execution"].get(stage)
    if previous is not None and previous != artifacts.json_value(identity):
        raise ValueError(f"The unfinished {stage} execution identity changed. "
                         "Restore the pinned packages/source/device/settings; incompatible optimizer state will not resume.")
    state["phase_execution"][stage] = artifacts.json_value(identity)
    artifacts.save_json(path, state)


def _publish(root, path, state, stage, index):
    state["stages"][stage] = Path(index).resolve().relative_to(Path(root).resolve()).as_posix()
    artifacts.save_json(path, state)
    return index


def primary_study(root, state_path, state, protocol, splits, execution=None, *, run=False):
    cached = stage_index(root, state, "primary")
    if cached is not None:
        return FreshStudy(root, cached, progress=print)
    if not run:
        raise FileNotFoundError("The new primary study is missing/incomplete. Training is disabled.")
    _pin_phase(state_path, state, "primary", execution)
    with training_progress("Aer primary"):
        study, index = run_fresh_study(root, splits, execution, base=protocol.base_config(),
            rates=protocol.rates, label=state["run_label"], force_retrain=False,
            progress=lambda event: print(event, flush=True))
    _publish(root, state_path, state, "primary", index)
    return study


def _saved_ablation_index(root, study, protocol):
    """Find a matching partial sweep for review without publishing it as complete."""
    from src.ablations import SWEEPS

    root = Path(root).resolve()
    report = study.report_path.relative_to(root).as_posix()
    matches = []
    selection = root / "results/ablations/review_selection.json"
    if selection.is_file():
        chosen = artifacts.load_json(selection)
        path = (root / chosen["index"]).resolve()
        if (not path.is_relative_to(root / "results/ablations")
                or chosen["primary_index"] != report
                or chosen["primary_sha256"] != artifacts._file_digest(study.report_path)
                or chosen["sha256"] != artifacts._file_digest(path)):
            raise ValueError("The explicit ablation review selection changed or belongs to another study.")
        candidates = [path]
    else:
        candidates = sorted((root / "results/ablations").glob("*/study.json"))
    for path in candidates:
        path = path.resolve()
        if not path.is_relative_to(root / "results/ablations"):
            raise ValueError("Saved ablation index leaves its project namespace.")
        saved = artifacts.load_json(path)
        settings = saved.get("protocol", {})
        if settings.get("original_report") == report:
            matches.append((path, settings))
    if not matches:
        if selection.is_file():
            raise ValueError("The explicitly selected ablation index belongs to another primary study.")
        return None
    if len(matches) != 1:
        raise ValueError("Multiple ablation studies match this primary study; select one explicitly.")
    path, settings = matches[0]
    problems = study.ablation_problems(protocol.folds)
    expected_teachers = {problem.key: problem.baseline["path"].name for problem in problems}
    keys, teachers = settings.get("problems", []), settings.get("teachers", [])
    if (settings.get("original_source") != study.source_fingerprint
            or settings.get("seed") != protocol.seed
            or settings.get("updates") != protocol.unlearning_steps
            or settings.get("sweeps") != artifacts.json_value(SWEEPS)
            or len(keys) != len(set(keys)) or len(keys) != len(teachers)
            or dict(zip(keys, teachers)) != expected_teachers):
        raise ValueError("Saved ablation protocol/teachers do not match this study.")
    return path


def component_study(root, state_path, state, study, protocol, execution=None, *, run=False,
                    review_partial=False):
    cached = stage_index(root, state, "ablations")
    if cached is not None:
        return cached
    if not run:
        return _saved_ablation_index(root, study, protocol) if review_partial else None
    _pin_phase(state_path, state, "ablations", execution)
    problems = study.ablation_problems(protocol.folds)
    with training_progress("Aer OFAT"), ablation_execution(root):
        index = run_study(study, problems, execution, baseline_checks=False,
            force_retrain=False, progress=lambda event: print(event, flush=True))
    return _publish(root, state_path, state, "ablations", index)


def mechanism_study(root, state_path, state, study, protocol, execution=None, *, run=False):
    cached = stage_index(root, state, "mechanisms")
    if cached is not None or not run:
        return cached
    _pin_phase(state_path, state, "mechanisms", execution)
    problems = study.ablation_problems(protocol.folds, protocol.mechanism_rates)
    with training_progress("Aer teacher controls"):
        index = run_mechanism_study(study, problems, execution)
    return _publish(root, state_path, state, "mechanisms", index)


def fixed_noise_study(root, state_path, state, study, protocol, execution=None, *, run=False):
    cached = stage_index(root, state, "fixed_noise")
    if cached is not None or not run:
        return cached
    _pin_phase(state_path, state, "fixed_noise", execution)
    unique = unique_condition_view(study)
    models, bindings = load_noise_inputs(unique, protocol.folds, "all")
    settings = NoiseExecution(device=execution.device, circuit_batch_size=128,
                              threads=execution.threads, memory_mb=execution.memory_mb)
    index = run_noise_study(unique, models, bindings, settings, allow_execution=True,
        force_evaluate=False, progress=lambda event: print(
            f"Fixed-weight noise {event['completed']}/{event['planned']}", flush=True))
    return _publish(root, state_path, state, "fixed_noise", index)


def noisy_study(root, state_path, state, study, protocol, torch_execution=None, *,
                run=False, torch_python=None):
    cached = stage_index(root, state, "noisy_training")
    if cached is not None or not run:
        return cached
    _pin_phase(state_path, state, "noisy_training", torch_execution)
    unique = unique_condition_view(study)
    problems, inputs, bindings = load_training_problems(unique, protocol.folds, "all")
    with TorchProcess(python=torch_python, device=torch_execution.device) as process:
        if process.fingerprint != torch_execution.runtime_fingerprint:
            raise ValueError("Torch runtime differs from the validated/pinned runtime.")
        with training_progress("PyTorch noisy"), torch_training_backend(process), noisy_training_execution(root):
            index = run_noisy_training(unique, problems, inputs, bindings, torch_execution,
                setting=NoiseSetting("combined", .01), allow_training=True, force_retrain=False,
                progress=lambda event: print(
                    f"Noisy fits {event['completed']}/{event['planned']}: {event['key']} ({event['status']})", flush=True))
    return _publish(root, state_path, state, "noisy_training", index)


def save_analysis_tables(tables, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if isinstance(table, pd.DataFrame) and len(table.columns):
            table.to_csv(destination / f"{name}.csv", index=False)
    return destination


def show_and_save_figures(figures, destination):
    """Explicit PNG display works both with Colab and noninteractive backends."""
    from IPython.display import Image, display
    import matplotlib.pyplot as plt
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        path = destination / f"{name}.png"
        figure.savefig(path, dpi=140, bbox_inches="tight")
        figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
        display(Image(filename=str(path)))
        plt.close(figure)
    return destination
