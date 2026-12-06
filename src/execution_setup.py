"""Bounded synthetic checks and execution settings for a T4 / 12-GiB host."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import os

import numpy as np
from qiskit_aer import AerSimulator

from src import artifacts
from src.config import BackendConfig
from src.models.noise import NoiseSetting
from src.models.noisy_training import NoisyBatchService
from src.models.parallel_aer import AerBatchService, AerExecution
from src.models.torch_schedule import schedule
from src.unlearning.methods import unlearning_loss_and_gradient
from tools.torch_noisy_service import TorchBatchService, TorchExecution


def host_memory_mb():
    try:
        import psutil
        return int(psutil.virtual_memory().available / 1024**2)
    except ImportError:
        return 4096


def select_aer_execution(circuit, directory, *, workers=3):
    """At most one CPU and one GPU candidate; exact settings remain pinned."""
    directory = Path(directory)
    path = directory / "aer_execution.json"
    if path.exists():
        return AerExecution(**artifacts.load_json(path)["selected"])
    rng = np.random.default_rng(6304)
    x, weights = rng.uniform(0, np.pi, (10, circuit.n_features)), rng.normal(0, .1, circuit.n_parameters)
    targets = np.eye(3)[np.arange(10) % 3]
    rows = []
    memory = min(3072, max(512, host_memory_mb() // 4))
    for device in ("CPU", "GPU"):
        if device not in AerSimulator().available_devices():
            continue
        candidate = AerExecution(device=device, workers=workers, threads=min(2, os.cpu_count() or 1),
                                 memory_mb=memory, circuit_batch_size=2048, gather_ms=2)
        try:
            with AerBatchService(circuit, BackendConfig(shots=None), candidate) as service:
                expected = service.model().loss_and_gradient(x, targets, weights)
                start = perf_counter()
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    outcomes = list(pool.map(lambda _: service.model().loss_and_gradient(x, targets, weights), range(workers)))
                elapsed = perf_counter() - start
                for outcome in outcomes:
                    np.testing.assert_allclose(outcome[1], expected[1], atol=1e-10, rtol=0)
                rows.append({**asdict(candidate), "passed": True,
                             "seconds": elapsed, "gradient_requests_per_second": workers / elapsed})
        except Exception as error:
            rows.append({**asdict(candidate), "passed": False, "error": str(error)})
        print(f"Synthetic Aer execution check: {device}: {rows[-1]['passed']}", flush=True)
    passing = [row for row in rows if row["passed"]]
    if not passing:
        raise RuntimeError("No Aer execution candidate passed; no research fit started.")
    best = max(passing, key=lambda row: row["gradient_requests_per_second"])
    selected = AerExecution(**{key: best[key] for key in AerExecution.__dataclass_fields__})
    artifacts.save_json(path, {"synthetic_only": True, "selected": asdict(selected), "candidates": rows})
    return selected


def _model_spec(circuit, process, setting):
    return {"operations": schedule(circuit), "n_parameters": circuit.n_parameters,
            "n_features": circuit.n_features, "device": process.device,
            "logit_scale": circuit.logit_scale,
            "one_qubit_strength": setting.level, "two_qubit_strength": 2 * setting.level,
            "readout_flip": setting.readout_error}


def validate_torch_against_aer(circuit, process, directory, *, tolerance=1e-9):
    """Compare actual production predictions, gradients, and an anchored objective."""
    directory = Path(directory)
    identity = {"circuit": asdict(circuit), "runtime": process.fingerprint,
                "source": artifacts.source_fingerprint(), "tolerance": tolerance}
    path = directory / f"torch_parity_{artifacts.fingerprint(identity)[:16]}.json"
    if path.exists():
        result = artifacts.load_json(path)
        if not result["passed"] or result["identity"] != artifacts.json_value(identity):
            raise ValueError("Invalid numerical compatibility receipt.")
        return result
    rng = np.random.default_rng(6304)
    x = rng.uniform(0, np.pi, (2, circuit.n_features))
    anchors = rng.uniform(0, np.pi, (2, circuit.n_features))
    weights = rng.uniform(-2, 2, circuit.n_parameters)
    original = weights + rng.normal(0, .03, circuit.n_parameters)
    targets, anchor_targets = np.eye(3)[[0, 2]], rng.dirichlet([1, 1, 1], 2)
    rows = []
    for setting in (NoiseSetting(), NoiseSetting("combined", .01)):
        expected_execution = AerExecution(device="CPU", workers=1, threads=1,
                                           memory_mb=512, circuit_batch_size=256)
        torch_execution = TorchExecution(device="GPU" if process.device.startswith("cuda") else "CPU",
                                         workers=2, max_models=2, prediction_rows=32,
                                         runtime_fingerprint=process.fingerprint)
        with NoisyBatchService(circuit, BackendConfig(shots=None), expected_execution, setting) as reference, \
                TorchBatchService(circuit, BackendConfig(shots=None), torch_execution, setting, process=process) as actual:
            a, b = reference.model(), actual.model()
            expected_p, actual_p = a.predict_proba(x, weights), b.predict_proba(x, weights)
            expected_loss, expected_g = a.loss_and_gradient(x, targets, weights)
            actual_loss, actual_g = b.loss_and_gradient(x, targets, weights)
            expected_u, expected_ug = unlearning_loss_and_gradient(a, x, anchors, [.6, .4, 0],
                anchor_targets, weights, original, 1., .01)
            actual_u, actual_ug = unlearning_loss_and_gradient(b, x, anchors, [.6, .4, 0],
                anchor_targets, weights, original, 1., .01)
            pairs = ((actual_p, expected_p), (actual_g, expected_g), (actual_ug, expected_ug),
                     (actual_loss, expected_loss), (actual_u, expected_u))
            for first, second in pairs:
                np.testing.assert_allclose(first, second, atol=tolerance, rtol=0)
            # Independent-model batching must not divide gradients by model count.
            spec = _model_spec(circuit, process, setting)
            grouped = process.call({"kind": "gradient", "model": spec,
                "features": np.stack([x, x]).tolist(), "weights": np.stack([weights, weights]).tolist(),
                "targets": np.stack([targets, targets]).tolist()})
            np.testing.assert_allclose(grouped["gradient"], np.stack([expected_g, expected_g]), atol=tolerance, rtol=0)
            row = {"noise": setting.describe(), "max_probability_error": float(np.max(np.abs(actual_p-expected_p))),
                   "max_gradient_error": float(np.max(np.abs(actual_g-expected_g))),
                   "max_unlearning_gradient_error": float(np.max(np.abs(actual_ug-expected_ug)))}
            rows.append(row)
            print(f"Six-input Torch/Aer parity: {setting.family}: passed", flush=True)
    result = {"identity": identity, "passed": True, "synthetic_only": True,
              "actual_runtime": process.runtime, "cases": rows}
    artifacts.save_json(path, result)
    return result


def select_torch_execution(circuit, process, directory, *, workers=6):
    directory = Path(directory)
    path = directory / f"torch_execution_{process.fingerprint[:16]}.json"
    if path.exists():
        saved = artifacts.load_json(path)
        if saved["selected"]["runtime_fingerprint"] != process.fingerprint:
            raise ValueError("The Torch/CUDA/helper runtime changed; strict optimizer continuation is blocked.")
        return TorchExecution(**saved["selected"])
    rng = np.random.default_rng(6304)
    setting = NoiseSetting("combined", .01)
    spec = _model_spec(circuit, process, setting)
    rows = []
    for count in (3, 6):
        x = rng.uniform(0, np.pi, (count, 10, circuit.n_features))
        weights = rng.normal(0, .1, (count, circuit.n_parameters))
        targets = np.eye(3)[rng.integers(0, 3, (count, 10))]
        request = {"kind": "gradient", "model": spec, "features": x.tolist(),
                   "weights": weights.tolist(), "targets": targets.tolist()}
        process.call(request)
        started = perf_counter()
        measured = process.call(request)
        elapsed = perf_counter() - started
        memory = measured["memory"]
        total = process.runtime.get("gpu_total_bytes", 0)
        safe = not total or memory.get("peak_allocated_bytes", 0) < .8 * total
        rows.append({"models": count, "seconds": elapsed, "models_per_second": count / elapsed,
                     "safe_memory": safe, "memory": memory})
        print(f"Synthetic Torch batch {count}: {count/elapsed:.2f} gradients/s", flush=True)
    passing = [row for row in rows if row["safe_memory"]]
    if not passing:
        raise RuntimeError("No Torch candidate retained a GPU memory reserve.")
    best = max(passing, key=lambda row: row["models_per_second"])
    selected = TorchExecution(device="GPU" if process.device.startswith("cuda") else "CPU",
        workers=workers, max_models=min(best["models"], best["memory"]["max_successful_gradient_models"]),
        prediction_rows=64, runtime_fingerprint=process.fingerprint)
    artifacts.save_json(path, {"synthetic_only": True, "selected": asdict(selected),
                               "runtime": process.runtime, "candidates": rows})
    return selected
