"""Execute the root notebook in guarded review mode; retain training provenance."""

import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager


def review_controls(notebook):
    source = next(cell.source for cell in notebook.cells
                  if cell.cell_type == "code" and cell.source.startswith("SAVED_RESULTS_ONLY"))
    settings = {}
    for node in ast.parse(source).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            raise ValueError("Unexpected execution-control statement.")
        value = node.value
        if isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.Not) and isinstance(value.operand, ast.Name):
            if not isinstance(settings.get(value.operand.id), bool):
                raise ValueError("Execution controls must depend only on known boolean settings.")
            result = not settings[value.operand.id]
        else:
            result = ast.literal_eval(value)
        settings[node.targets[0].id] = result
    flags = {key: value for key, value in settings.items() if key.startswith(("RUN_", "FORCE_", "DOWNLOAD_"))}
    if settings.get("SAVED_RESULTS_ONLY") is not True or any(flags.values()):
        raise ValueError("Saved review requires every training/download/force flag to be disabled.")
    if not any(cell.cell_type == "code" and cell.source.startswith("INSTALL_REQUIREMENTS = False")
               for cell in notebook.cells):
        raise ValueError("Package installation must be explicitly disabled.")
    return flags


def review(root):
    root = Path(root).resolve()
    target = root / "main_project.ipynb"
    notebook = nbformat.read(target, as_version=4)
    flags = review_controls(notebook)
    directory = root / "results/reviews" / datetime.now(timezone.utc).strftime("execution_%Y%m%dT%H%M%S%fZ")
    directory.mkdir(parents=True)
    before = hashlib.sha256(target.read_bytes()).hexdigest()
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv[0] = sys.executable
    def started(cell, cell_index, **kwargs):
        if cell.cell_type == "code":
            print(f"Saved review cell {cell_index + 1}/{len(notebook.cells)}", flush=True)
    client = NotebookClient(notebook, km=manager, timeout=900, resources={"metadata": {"path": str(root)}},
                            on_cell_start=started, record_timing=True)
    audit = nbformat.v4.new_code_cell('''
import json, sys
assert SAVED_RESULTS_ONLY and not any(enabled_stages.values())
assert not INSTALL_REQUIREMENTS and not DOWNLOAD_MNIST_IF_MISSING
assert review_guard is not None and 'torch' not in sys.modules
assert study.index['complete']
rows = ablation_results['summary'] if ablation_results is not None else pd.DataFrame()
if not rows.empty:
    assert not rows.duplicated(['problem', 'parameter', 'value']).any()
    variants = rows[~rows.parameter.isin(['baseline', 'uniform'])]
else:
    variants = rows
audit_summary = {'complete_primary_fits': len(study.runs), 'verified_ablation_results': len(variants),
    'saved_results_only': True, 'training_performed': False, 'predictions_generated': False,
    'active_pytorch_imported': False, 'duplicate_configurations': 0}
if 'checkpoint_bundle_verified' in variants:
    audit_summary['full_ablation_checkpoint_bundles'] = int(variants.checkpoint_bundle_verified.sum())
    audit_summary['numeric_exports_only'] = int((~variants.checkpoint_bundle_verified).sum())
if ablation_results is not None:
    audit_summary['ablation_coverage_complete'] = bool(ablation_results['coverage'].completed.all())
if noisy_index is not None:
    noisy_saved = artifacts.load_json(noisy_index)
    assert noisy_saved['complete'] and noisy_results is not None
    assert noisy_results['coverage'].completed.all()
    assert not noisy_results['summary'].duplicated(
        ['condition', 'fold', 'role', 'training_regime', 'deployment']).any()
    audit_summary['complete_noisy_fits'] = len(noisy_saved['supervised']) + len(noisy_saved['unlearned'])
    audit_summary['noisy_deployment_prediction_files'] = len(noisy_saved['evaluations'])
if 'fashion' in globals():
    assert fashion.index['complete']
    assert fashion_results['ablations']['coverage'].completed.all()
    assert len(fashion.problems) == 81
    assert len(fashion.checked_optimizers) == int(fashion.coverage().completed.sum())
    assert not combined_results['fold_summary'].duplicated(
        ['dataset', 'seed', 'attack', 'poison_rate', 'model', 'metric']).any()
    audit_summary['fashion_coverage'] = fashion.coverage().to_dict('records')
    audit_summary['fashion_verified_model_bundles'] = len(fashion.runs)
    audit_summary['datasets_displayed'] = ['mnist', 'fashion_mnist']
print(json.dumps(audit_summary))
''')
    try:
        with client.setup_kernel(cwd=str(root), env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                "MPLBACKEND": "Agg", "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"}):
            client.reset_execution_trackers()
            for number, cell in enumerate(notebook.cells):
                client.execute_cell(cell, number)
            notebook.cells.append(audit)
            try:
                client.execute_cell(audit, len(notebook.cells) - 1)
            finally:
                notebook.cells.pop()
    except BaseException:
        nbformat.write(notebook, directory / "failed_review.ipynb")
        raise
    record = {"flags": flags, "python": sys.executable, "completed_utc": datetime.now(timezone.utc).isoformat(),
              "before_notebook_sha256": before, "cells": len(notebook.cells),
              "saved_results_only": True, "research_training_executed": False,
              "quantum_predictions_generated": False, "active_pytorch_imported": False,
              "audit_outputs": list(audit.outputs)}
    (directory / "execution.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    notebook.metadata["qml_saved_review"] = {"completed_utc": record["completed_utc"],
        "execution_record": (directory / "execution.json").relative_to(root).as_posix(),
        "saved_results_only": True, "experimental_training_performed": False}
    nbformat.write(notebook, target)
    print("Saved review completed:", directory.relative_to(root), flush=True)
    for output in audit.outputs:
        if output.output_type == "stream":
            print(output.text, flush=True)


if __name__ == "__main__":
    review(Path(__file__).resolve().parents[1])
