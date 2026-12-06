"""Observe active optimizer callbacks; never scan Drive to produce a heartbeat."""

from contextlib import contextmanager
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from unittest.mock import patch
import faulthandler
import sys


@contextmanager
def training_progress(label, seconds=30):
    from src import training
    from src.unlearning import methods
    original = training.optimize
    active, lock, stop = {}, Lock(), Event()
    started = monotonic()
    last_change = [started]

    def observed(initial_weights, objective, evaluate, config, selection_metric,
                 callback=None, **kwargs):
        checkpoint = kwargs.get("checkpoint_path")
        if checkpoint:
            checkpoint = Path(checkpoint)
            name = (checkpoint.parent.parent.name if checkpoint.parent.name == "checkpoints"
                    else checkpoint.parent.name)
        else:
            name = f"job_{id(objective)}"
        def report(row):
            with lock:
                active[name] = (int(row["step"]), config.steps)
                last_change[0] = monotonic()
            print(f"[{label} {monotonic()-started:.0f}s] {name}: "
                  f"update {row['step']}/{config.steps}", flush=True)
            if callback:
                callback(row)
        with lock:
            active[name] = (0, config.steps)
        print(f"[{label}] START {name}; last committed optimizer state will be resumed if present", flush=True)
        try:
            return original(initial_weights, objective, evaluate, config, selection_metric,
                            callback=report, **kwargs)
        finally:
            with lock:
                active.pop(name, None)
    def heartbeat():
        last_dump = started
        while not stop.wait(seconds):
            with lock:
                snapshot = dict(active)
            short = "; ".join(f"{name[-22:]} {step}/{budget}" for name, (step, budget) in snapshot.items())
            print(f"[{label} {monotonic()-started:.0f}s] HEARTBEAT: "
                  f"{len(snapshot)} active optimizers; {short or 'preparing/saving/evaluating'}", flush=True)
            if snapshot and monotonic() - max(last_change[0], last_dump) > 600:
                print(f"[{label}] Possible stall: no observed evaluation-step progress for 10 minutes. Thread stacks follow.", flush=True)
                faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                last_dump = monotonic()
    observer = Thread(target=heartbeat, name="training-heartbeat", daemon=True)
    observer.start()
    try:
        with patch.object(training, "optimize", observed), patch.object(methods, "optimize", observed):
            yield
    finally:
        stop.set()
        observer.join()
