"""Rebuild the unexecuted, single-entry notebook for this fresh study."""

import json
from pathlib import Path
from textwrap import dedent


cells = []


def markdown(source):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": dedent(source).strip().splitlines(True)})


def code(source):
    cells.append({"cell_type": "code", "metadata": {}, "source": dedent(source).strip().splitlines(True),
                  "execution_count": None, "outputs": []})


markdown(r"""
# Distribution-guided quantum unlearning under low-rate poisoning

This notebook reviews or executes the current study using project-relative paths.
Seed: **6304**. Saved models are reused after verification. Explicit training mode
fits missing models within the selected study. Each model keeps its actual training
backend, environment and source; the current review is recorded separately.

**Research question:** At what levels of training-data poisoning, if any, does
distribution-guided quantum machine unlearning begin to lose effectiveness, and
which underlying components contribute to any observed degradation?

We do not assume that poisoning must damage the model or that guidance must beat
uniform unlearning. A robust response is also a valid result.
""")
markdown("""
## 1. Runtime and project setup
### 1.1 Check GPU and host memory first
Check the available GPU and host memory. GPU memory usage alone is not throughput.
The later preflight measures actual gradient throughput using bounded batches.
""")
code("""
import os
import sys
import subprocess
from pathlib import Path

print("Python:", sys.version.split()[0])
print("CPU cores:", os.cpu_count())
try:
    import psutil
    print("Host RAM (GiB):", round(psutil.virtual_memory().total / 1024**3, 2))
except ImportError:
    print("psutil is not installed yet.")
try:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
                          "--format=csv,noheader"], capture_output=True, text=True)
    print("GPU (name, total MiB, used MiB):", gpu.stdout.strip() or gpu.stderr.strip())
except FileNotFoundError:
    print("No NVIDIA runtime detected. Normal Aer has a CPU fallback.")
""")
markdown("""
### 1.2 Locate this project
Open the notebook from the project directory. Data, checkpoints and results use
paths relative to that directory, so the folder can be moved to another machine.
""")
code("""
working_directory = Path.cwd().resolve()
candidates = (working_directory, *working_directory.parents)
PROJECT_ROOT = next((path for path in candidates
    if (path / "src/study_protocol.py").is_file()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Open this notebook from the complete project directory.")
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
print("Durable project:", PROJECT_ROOT)
""")
markdown("""
### 1.3 Dependencies
Installation is optional and explicit. If packages are missing, enable installation,
run this cell, **restart the runtime**, then set the flag back to False and restart
from section 1. Keep package versions unchanged while resuming an unfinished study.
The normal Aer CPU package is supported; CUDA-enabled PyTorch supplies noisy training.
""")
code("""
INSTALL_REQUIREMENTS = False
if INSTALL_REQUIREMENTS:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    raise RuntimeError("Installation finished. Restart the runtime before continuing.")

import importlib.util
required = ["numpy", "scipy", "sklearn", "pandas", "matplotlib", "qiskit", "qiskit_aer", "pylatexenc"]
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise ImportError(f"Missing {missing}. Use the installation flag above, then restart.")
""")
markdown("""
## 2. Execution controls and fixed scientific settings
### 2.1 First run, resume, or saved review
First run: keep the stage flags enabled and `FORCE_NEW_STUDY=False`.
Resume: use the same folder/source/packages/runtime and leave force False. Completed
models load. If the runtime expired during a model, that unfinished fit may restart;
completed fits are reused. An interrupt within the same runtime can reuse local state.

For analysis only, restart the runtime and select `SAVED_RESULTS_ONLY=True`.
Optional missing stages are reported. A missing primary study stops review without
starting training. To continue only noisy fits, disable the other four stage flags
but still execute setup and primary loading in order.
""")
code("""
SAVED_RESULTS_ONLY = True  # False explicitly enables unfinished stages below.
FORCE_NEW_STUDY = False  # True creates a separate attempt; return to False afterward.
RUN_PRIMARY = not SAVED_RESULTS_ONLY
RUN_ABLATIONS = not SAVED_RESULTS_ONLY
RUN_MECHANISMS = not SAVED_RESULTS_ONLY
RUN_NOISY_TRAINING = not SAVED_RESULTS_ONLY
RUN_FIXED_NOISE = not SAVED_RESULTS_ONLY
DOWNLOAD_MNIST_IF_MISSING = not SAVED_RESULTS_ONLY
TORCH_DEVICE = "GPU"  # Explicit CUDA requirement for the noisy fits.
CHECKPOINT_SAVE_POLICY = "model_complete"  # Save after each model finishes.
""")
code("""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Display exported PNGs inline without native GUI windows.
import matplotlib.pyplot as plt
from dataclasses import asdict
from IPython.display import Image, display
from src import artifacts
from src.study_protocol import StudyProtocol, prepare_new_splits
from src import updated_workflow as workflow
from src.evaluation.analysis_cache import analysis_tables

protocol = StudyProtocol()  # All scientific defaults live in one place.
config = protocol.base_config()
STUDY_FOLDS = protocol.folds
print("Seed:", protocol.seed, "| PCA inputs:", protocol.n_features,
      "| Qubits:", 6, "| Folds:", STUDY_FOLDS)
display(pd.DataFrame([{"setting": key, "value": str(value)} for key, value in asdict(protocol).items()]))
""")
code("""
review_guard = None
if SAVED_RESULTS_ONLY:
    from src.evaluation.saved_results import protect_review, require_review_flags
    require_review_flags(FORCE_NEW_STUDY=FORCE_NEW_STUDY, RUN_PRIMARY=RUN_PRIMARY,
        RUN_ABLATIONS=RUN_ABLATIONS, RUN_MECHANISMS=RUN_MECHANISMS,
        RUN_NOISY_TRAINING=RUN_NOISY_TRAINING, RUN_FIXED_NOISE=RUN_FIXED_NOISE,
        DOWNLOAD_MNIST_IF_MISSING=DOWNLOAD_MNIST_IF_MISSING)
    review_guard = protect_review()  # Keep alive; restart kernel to leave review mode.

STATE_PATH, state = workflow.open_study(PROJECT_ROOT, protocol,
    saved_only=SAVED_RESULTS_ONLY, force_new_attempt=FORCE_NEW_STUDY)
STUDY_DIRECTORY = STATE_PATH.parent
ANALYSIS_DIRECTORY = STUDY_DIRECTORY / "analysis"
print("Selected study index:", STATE_PATH)
if SAVED_RESULTS_ONLY:
    review_record = workflow.record_review(PROJECT_ROOT, STATE_PATH, state)
    print("Current review record:", review_record)
""")
markdown("""
### 2.2 Check the same study before continuing
Keep FORCE_NEW_STUDY=False when reconnecting, and leave unfinished stages enabled.
Run All from the same project directory. The check below shows completed, unfinished,
and not-started stages. Changed source/settings or a missing saved-study pointer stop
execution instead of silently starting from scratch. Completed models are verified
individually when loaded; this check does not scan every model or prediction file.
""")
code("""
enabled_stages = {"primary": RUN_PRIMARY, "ablations": RUN_ABLATIONS,
    "mechanisms": RUN_MECHANISMS, "noisy_training": RUN_NOISY_TRAINING,
    "fixed_noise": RUN_FIXED_NOISE}
resume_status = workflow.resume_check(PROJECT_ROOT, state, enabled_stages)
if SAVED_RESULTS_ONLY and (PROJECT_ROOT / "results/ablations/review_selection.json").is_file():
    selection = artifacts.load_json(PROJECT_ROOT / "results/ablations/review_selection.json")
    resume_status.loc[resume_status.stage == "ablations", ["status", "resume_action", "index"]] = [
        "saved review selected", "Verify planned configuration coverage in Section 8.1", selection["index"]]
display(resume_status)
print("Resume check passed. Completed models are reused; unfinished models may restart after runtime expiry.")
""")
markdown("""
### 2.3 Durable storage and checkpoints
Optimizer updates stay on the runtime-local disk. After each model finishes training,
its checkpoint and final artifacts are saved under results/runs and verified. There are no
periodic optimizer uploads. If the session expires during a model, that unfinished
model may restart; all previously completed models remain available and are skipped.
The same source/configuration/environment is required to resume an unfinished model.
Completed fits remain available without retraining. This cell performs no global scan.
""")
code("""
if not SAVED_RESULTS_ONLY:
    os.environ["QML_CHECKPOINT_POLICY"] = CHECKPOINT_SAVE_POLICY
if not SAVED_RESULTS_ONLY:
    from src.checkpoint_storage import verify_checkpoint_storage
    storage = verify_checkpoint_storage(PROJECT_ROOT)
    print("Checkpoint storage verified:", storage)
    print("Permanent model/checkpoint folders:", PROJECT_ROOT / "results/runs")
else:
    print("Saved review: no storage probe, fitting, or simulation.")
""")
markdown(r"""
## 3. Data and poisoning design
### 3.1 Build exact memberships once
Use **999 images (333 per digit)** and three stratified folds. Each fold has 532 train,
134 validation and 333 test images. Preprocessing and model selection use training
and validation data only. Prior development-record IDs are excluded from this new sample.

Per image: divide by 255, normalize the 784-vector to unit L2 norm, fit **six-component
PCA on training records only**, and map features to clipped $[0,pi]$ angles using
training-fitted scaling. Retained-data retraining fits a separate preprocessor.
""")
code("""
from src.evaluation.preparation import prepare_outputs, load_outputs

splits = None
preparation_directory = STUDY_DIRECTORY / "preparation"
if not SAVED_RESULTS_ONLY:
    splits = prepare_new_splits(PROJECT_ROOT, protocol, download=DOWNLOAD_MNIST_IF_MISSING)
    preparation, preparation_images = prepare_outputs(splits, protocol, preparation_directory)
else:
    preparation, preparation_images = load_outputs(preparation_directory)
display(preparation["memberships"])
""")
markdown("""
### 3.2 Requested budgets, realized poison counts and aliases
Label flipping selects digit-0 training records and changes their observed labels to 2.
Feature randomization selects digit-2 records, replaces the complete vector with an
independent normalized real Gaussian vector, and preserves label 2 and signed values.
Validation and test records remain clean.

Rates are percentages of the **eligible class**, not all training images. Selection is
rounded down. Here 0.5% selects zero records. Some other requested rates select identical
records; these are aliases sharing fits, not additional independent observations.
""")
code("""
budgets = preparation["poison_budgets"]
display(budgets[budgets.fold == 0].round(4))
fit_plan = preparation["fit_plan"]
display(fit_plan.groupby(["stage", "role"], as_index=False).fits.sum())
print("Planned distinct VQC fits:", int(fit_plan.fits.sum()))
print("These are planned fits, not completed results. Classical fits/predictions are separate.")
""")
markdown("""
### 3.3 Inspect selected poisoning examples
The signed color scale is deliberate for feature randomization. Label flipping keeps
the image unchanged and changes its training label. These examples are training data.
""")
code("""
for name in ("label_flip_10pct_examples", "feature_randomization_10pct_examples"):
    display(Image(filename=str(preparation_images[name])))
""")
markdown("""
### 3.4 PCA variance and frozen-clean preprocessing diagnostics
The variance table describes compression in the selected six-input representation.
It is not a classification score. Input-change plots use clean training-fitted PCA
as a diagnostic; poisoned original models fit their own training preprocessor.
Zero input change for label flipping is expected because only labels change.
""")
code("""
display(preparation["pca_variance"].round(4))
display(preparation["input_diagnostics"].query("poison_rate == 0.10").round(4))
display(Image(filename=str(preparation_images["training_input_changes"])))
""")
markdown(r"""
## 4. Quantum model and fixed unlearning objective
### 4.1 Six-input circuit
Use six qubits and six PCA angles. Each of the two encoding blocks applies input RY
rotations on all six qubits and adjacent feature-pair interactions, followed by three
trainable ansatz repeats. This is our explicit **six-input adaptation** of Malik et al.'s
encoding. The trainable count stays 72; this circuit has 56 CX gates.

Read the three Pauli-Z expectations on qubits 3, 4 and 5, and apply the existing
three-class softmax. Noisy optimization uses the same gate schedule and classical head.
""")
code("""
from src.models.circuits import build_malik_circuit, circuit_resources

circuit = build_malik_circuit(config.circuit)
resources = circuit_resources(circuit)
resources["trainable_angles"] = config.circuit.n_parameters
resources["input_angles"] = protocol.n_features
display(pd.DataFrame([resources]))
workflow.show_and_save_figures({"six_input_circuit": circuit.draw("mpl", fold=42)},
                              ANALYSIS_DIRECTORY / "circuit")
""")
markdown(r"""
### 4.2 Original, retrained, guided and uniform models
The gold reference is the clean three-class original. Poisoned originals use observed
training labels. Matched retraining removes the exact **observed-label-2** records:
this includes flipped zeros. It does not restore their original labels. Identical
retained problems share a newly trained reference within this study.

Guided and uniform methods start at the same original weights and freeze the original
preprocessing, calibration membership, retained anchors and original teacher predictions.
Guided uses one global target with $q_2=0$; uniform uses $(0.5,0.5,0)$.

$$L=\operatorname{CE}_F(q,p_\theta)+\alpha\operatorname{CE}_A(p_{orig},p_\theta)
    +\lambda\|\theta-\theta_{orig}\|_2^2.$$

Defaults: alpha 1, lambda .01, beta 1, anchor fraction .25. There are 300 supervised
updates and 100 unlearning updates, batch 10. Low digit-2 recall/confidence indicates
behavioral forgetting, not certified deletion. Retained accuracy and matched retraining
KL must also be examined.
""")
markdown("""
## 5. Bounded execution preflight
### 5.1 Select and pin Aer execution
Three independent optimizer threads share one Aer owner. A bounded synthetic check
selects the fastest verified available CPU/GPU candidate. GPU use requires a compatible
Aer build; CPU Aer remains valid for the six-qubit normal model. No research fits occur
in this preflight. Execution settings remain pinned for strict continuation.
""")
code("""
from src.execution_setup import select_aer_execution

performance_directory = STUDY_DIRECTORY / "execution"
aer_execution = None
aer_stages = {"primary": RUN_PRIMARY, "ablations": RUN_ABLATIONS,
              "mechanisms": RUN_MECHANISMS, "fixed_noise": RUN_FIXED_NOISE}
aer_needed = any(enabled and workflow.stage_index(PROJECT_ROOT, state, name) is None
                 for name, enabled in aer_stages.items())
if aer_needed:
    aer_execution = select_aer_execution(config.circuit, performance_directory, workers=3)
    display(pd.DataFrame([asdict(aer_execution)]))
else:
    print("Completed Aer stages will be loaded; no execution benchmark needed.")
""")
markdown("""
### 5.2 Validate the actual noisy engine against Aer
Noisy training uses **PyTorch FP64 exact density evolution and autodiff**. A single
persistent CUDA process batches independent models. The preflight checks actual
predictions, all 72 gradients, the anchored unlearning objective and multi-model
gradient scaling against Aer, both ideal and combined p=.01 noise.

Only small synthetic batches of three and six models are benchmarked. Logical batch
size stays 10; model batching does not mix optimizer states or folds. The worker closes
after preflight and is reopened for noisy training, avoiding an idle CUDA allocation
during normal Aer training. Saved review starts no PyTorch worker.
""")
code("""
from src.execution_setup import validate_torch_against_aer, select_torch_execution
from tools.torch_noisy_service import TorchProcess

torch_execution = None
torch_needed = RUN_NOISY_TRAINING and workflow.stage_index(PROJECT_ROOT, state, "noisy_training") is None
if torch_needed:
    with TorchProcess(device=TORCH_DEVICE) as process:
        parity = validate_torch_against_aer(config.circuit, process, performance_directory)
        torch_execution = select_torch_execution(config.circuit, process, performance_directory, workers=6)
        display(pd.DataFrame(parity["cases"]))
        print("Actual noisy runtime:", process.runtime)
    display(pd.DataFrame([asdict(torch_execution)]))
else:
    print("No noisy worker needed: results are complete or noisy execution is disabled.")
""")
markdown("""
## 6. Train or resume the new models
The execution cells come before the larger analysis exports so plotting does not
delay unfinished model training. Each stage reuses its own completed compatible
checkpoints. Progress reports starts, committed updates and a 30-second heartbeat.
Do not edit source or settings while a study is running.

### 6.1 Normal originals, retraining references, guided and uniform models
All folds are eligible concurrently. Each optimizer has separate weights, Adam state,
RNG stream and checkpoint. Identical record-level problems share fits within this study.
""")
code("""
study = workflow.primary_study(PROJECT_ROOT, STATE_PATH, state, protocol, splits,
                               aer_execution, run=RUN_PRIMARY)
print("Completed normal fits:", len(study.runs))
print("Primary index:", study.report_path)
""")
markdown("""
### 6.2 One-factor alpha, lambda and beta ablations
Use clean and both attacks at every distinct 0-10% budget, across all three folds.
Requested rates with identical poisoned records share a fit. Change one
parameter at a time. Alpha=0 removes the anchor loss; lambda=0 removes the parameter
penalty; beta changes the frozen target sharpness. Reuse this study's default/uniform
fits. The default plan contains 972 nondefault guided fits. This is an OFAT sweep.
""")
code("""
ablation_index = workflow.component_study(PROJECT_ROOT, STATE_PATH, state, study, protocol,
    aer_execution, run=RUN_ABLATIONS, review_partial=SAVED_RESULTS_ONLY)
if ablation_index is not None:
    ablation_complete = artifacts.load_json(ablation_index)["complete"]
    print("Ablation index:", ablation_index)
    if artifacts.load_json(ablation_index).get("review_only"):
        print("Combined saved-result review; verified planned coverage is shown in Section 8.1.")
    else:
        print("Original sweep completion flag:", ablation_complete)
else:
    print("No saved ablation study is available; execution remains disabled.")
from src.evaluation import ablation_review
ablation_review_index = (ablation_review.selected_review(PROJECT_ROOT, study.report_path, full_index=ablation_index)
                         if SAVED_RESULTS_ONLY else None)
if ablation_review_index is not None:
    print("Additional verified numeric exports:", ablation_review_index)
    print("These saved predictions are separate from complete optimizer checkpoints.")
""")
markdown("""
### 6.3 Separate target and anchor mechanisms
For both attacks at 1/5/10%, use two diagnostic controls: replace only the calibration
teacher predictions defining q, or only the retained-anchor soft predictions, using
the same-fold clean teacher on exact matched training IDs. Hold the poisoned parent
weights, parent PCA, record memberships, parameter anchor, seed and budget fixed.
These 36 fits diagnose components; they are not a new deployable unlearning method.
""")
code("""
mechanism_index = workflow.mechanism_study(PROJECT_ROOT, STATE_PATH, state, study, protocol,
                                         aer_execution, run=RUN_MECHANISMS)
print("Mechanism-control index:", mechanism_index or "Not completed / disabled")
""")
markdown("""
### 6.4 New noisy originals, retraining references, guided and uniform models
Combined gate depolarizing/readout p=.01 acts **inside optimization**. The joint
two-qubit depolarizing strength is .02; one-qubit strength/readout flip are .01.
Use all unique primary conditions and all three folds: 285 planned fits. Recompute
and freeze noisy teachers before unlearning. Keep 300/100 updates and batch 10.

Six independent optimizer threads feed one persistent PyTorch CUDA owner. Bounded
model batching improves throughput without creating one CUDA process per fold.
Completed models are skipped. Compatible runtime-local state can resume within the
same session; after runtime expiry an unfinished fit may restart.
""")
code("""
noisy_index = workflow.noisy_study(PROJECT_ROOT, STATE_PATH, state, study, protocol,
                                  torch_execution, run=RUN_NOISY_TRAINING)
print("Noisy-training index:", noisy_index or "Not completed / disabled")
""")
markdown("""
### 6.5 Fixed-weight deployment noise
Hold normal trained weights fixed and evaluate zero noise plus five channel families
at p=.001/.005/.01/.02. Use Aer exact density probabilities and separate 2048-shot
readouts. Reuse equivalent rate aliases. Match the noise profile of each retraining
reference when calculating KL. These are synthetic channels, not hardware calibration.
""")
code("""
noise_index = workflow.fixed_noise_study(PROJECT_ROOT, STATE_PATH, state, study, protocol,
                                        aer_execution, run=RUN_FIXED_NOISE)
print("Fixed-weight noise index:", noise_index or "Not completed / disabled")
""")
markdown("""
## 7. Primary results and poisoning response
### 7.1 Load verified tables once
Tables are built from saved model predictions and cached as checksummed CSVs.
Later reviews reuse these CSVs. Missing experimental values are never invented.
Fold SD is descriptive: these folds share a dataset and are not independent seeds.
""")
code("""
from src.evaluation import fresh_analysis
from src.evaluation.response_analysis import response_tables, response_figures

primary_tables = analysis_tables(study.report_path, ANALYSIS_DIRECTORY / "primary",
                                 lambda: fresh_analysis.study_tables(study))
response = response_tables(primary_tables)
workflow.save_analysis_tables(response, ANALYSIS_DIRECTORY / "response")
roles = ["poisoned", "poisoned_guided", "poisoned_uniform", "retrained_poisoned"]
display(primary_tables["fold_summary"].query("model in @roles").round(4))
classical = primary_tables["fold_summary"]
classical_roles = ["clean_majority", "clean_logistic", "clean_linear_svm", "clean_rbf_svm"]
classical = classical[classical.model.isin(classical_roles) & (classical.metric == "accuracy")]
if not classical.empty:
    print("New clean classical baselines on the same six features:")
    display(classical.round(4))
""")
markdown("""
### 7.2 Retained utility, forgetting and retraining agreement
Higher retained 0/1 accuracy is better. Lower digit-2 recall and mean p(2) describe
stronger behavioral forgetting. Lower KL means closer agreement with matched
retraining. Conditional KL renormalizes over 0/1 and can hide forgotten-class mass;
inspect full KL and per-class recall as well.
""")
code("""
workflow.show_and_save_figures(fresh_analysis.comparison_figures(primary_tables),
                              ANALYSIS_DIRECTORY / "primary/figures")
""")
markdown("""
### 7.3 Where does effectiveness change?
Compare each poisoned guided model with the same-fold clean guided model from this
new study. Positive worsening means lost retained accuracy, increased forgotten recall/
confidence, or increased conditional KL. Inspect magnitude and fold consistency; do
not label an isolated fluctuation as a universal damage threshold.
""")
code("""
display(response["response_summary"].round(4))
display(primary_tables["targets"].query("model == 'poisoned_guided'").round(4))
workflow.show_and_save_figures(response_figures(primary_tables, response),
                              ANALYSIS_DIRECTORY / "response/figures")
""")
markdown("""
### 7.4 Inspect per-class errors and optimization histories
Fold 0 is shown as an example; the aggregate tables above use all three folds.
Check whether deterioration is already present in original models or appears during
unlearning. Do not interpret lower all-class accuracy after class-level forgetting
as a failure by itself.
""")
code("""
workflow.show_and_save_figures(fresh_analysis.detailed_figures(study, fold=0),
                              ANALYSIS_DIRECTORY / "primary/details")
""")
markdown("""
## 8. Parameter and teacher mechanisms
### 8.1 Alpha, lambda and beta response
Read paired changes relative to the matched default guided model. The availability
table separates completed fits from the full planned sweep and shows checkpoint
coverage. Missing results stay absent. Each configuration contributes once.
Check available folds and recorded CPU/GPU training provenance before comparing
partial means. Stronger guidance or regularization is not assumed to be better.
""")
code("""
from src.evaluation import ablation_analysis

ablation_results = None
if ablation_review_index is not None:
    selected_ablation_index = ablation_review_index
    build_ablation_tables = lambda: ablation_review.study_tables(ablation_review_index, PROJECT_ROOT, study)
else:
    selected_ablation_index = ablation_index
    build_ablation_tables = lambda: ablation_review.complete_bundle_tables(ablation_index, PROJECT_ROOT)
if selected_ablation_index is not None:
    ablation_results = analysis_tables(selected_ablation_index, ANALYSIS_DIRECTORY / "ablations",
                                       build_ablation_tables)
    if "availability_summary" in ablation_results:
        display(ablation_results["availability_summary"])
        print("Full checkpoint bundles:", int(ablation_results["availability_summary"].full_checkpoint_bundles.sum()))
    display(ablation_results["coverage"].groupby("parameter").completed.agg(["sum", "count"]))
    print("All planned parameter configurations verified:", bool(ablation_results["coverage"].completed.all()))
    display(ablation_results["paired_fold_summary"].round(4))
    workflow.show_and_save_figures(ablation_analysis.comparison_figures(ablation_results),
                                  ANALYSIS_DIRECTORY / "ablations/figures")
else:
    print("No verified ablation results are available.")
""")
markdown("""
### 8.2 Target-only and anchor-only controls
The teacher audit reports target shifts and anchor disagreement before control
optimization. Compare control models with matching guided/uniform runs. Any effect
belongs to the specified intervention at this architecture, dataset and budget;
it does not isolate every possible causal pathway through poisoned training.
""")
code("""
from src.mechanism_study import mechanism_tables, mechanism_figures

mechanism_results = None
if mechanism_index is not None:
    mechanism_results = analysis_tables(mechanism_index, ANALYSIS_DIRECTORY / "mechanisms",
        lambda: mechanism_tables(mechanism_index, PROJECT_ROOT))
    display(mechanism_results["teacher_audit"].round(4))
    display(mechanism_results["fold_summary"].round(4))
    workflow.show_and_save_figures(mechanism_figures(mechanism_results),
                                  ANALYSIS_DIRECTORY / "mechanisms/figures")
else:
    print("No completed teacher-control study is selected.")
""")
markdown("""
## 9. Device-noise results
### 9.1 Fixed weights under deployment noise
The first analysis may take time to verify saved predictions. Its numeric CSV cache
makes later reviews faster. These tables concern inference noise, not noisy training.
""")
code("""
from src.evaluation.noise_analysis import noise_tables, noise_figures

noise_results = None
if noise_index is not None:
    noise_results = analysis_tables(noise_index, ANALYSIS_DIRECTORY / "fixed_noise",
        lambda: noise_tables(noise_index, PROJECT_ROOT)[1])
    display(noise_results["coverage"].completed.agg(["sum", "count"]))
    display(noise_results["fold_summary"].round(4))
    workflow.show_and_save_figures(noise_figures(noise_results),
                                  ANALYSIS_DIRECTORY / "fixed_noise/figures")
else:
    print("No completed fixed-weight noise study is selected.")
""")
markdown("""
### 9.2 Training with noise versus ideal training
Both regimes are trained within this new study. Compare them under the same ideal
or noisy deployment profile, with matched retraining references. Noisy fits use the
validated PyTorch density/autodiff engine; normal fits use Aer. Actual source,
device, environment and backend provenance remain in the model manifests.
""")
code("""
from src.evaluation.noisy_training_analysis import noisy_training_tables, noisy_training_figures

noisy_results = None
if noisy_index is not None:
    noisy_results = analysis_tables(noisy_index, ANALYSIS_DIRECTORY / "noisy_training",
        lambda: noisy_training_tables(noisy_index, PROJECT_ROOT)[1])
    display(noisy_results["coverage"].groupby(["training_regime", "deployment"]).completed.agg(["sum", "count"]))
    display(noisy_results["fold_summary"].round(4))
    workflow.show_and_save_figures(noisy_training_figures(noisy_results),
                                  ANALYSIS_DIRECTORY / "noisy_training/figures")
else:
    print("No completed noisy-training study is selected.")
""")
markdown("""
## 10. Report preparation and limits
### 10.1 Saved table locations
Upload these CSVs and the paired figures for report writing. Use completed coverage,
actual poison counts, and this study's configuration when describing evidence.
The code does not fill in a conclusion in advance.
""")
code("""
print("Study:", STATE_PATH)
print("Preparation:", preparation_directory)
print("Tables and figures:", ANALYSIS_DIRECTORY)
for section in ("primary", "response", "ablations", "mechanisms", "fixed_noise", "noisy_training"):
    directory = ANALYSIS_DIRECTORY / section
    files = sorted(path.name for path in directory.glob("*.csv"))
    print(section + ":", ", ".join(files) or "No completed tables")
""")
markdown("""
### 10.2 Interpretation checklist
- Report poisoning damage in original models separately from changes during unlearning.
- Assess retained accuracy, forgotten recall/confidence, retraining KL and target shifts together.
- State where effects are consistent across folds and where they are inconclusive.
- Reused rate aliases/retraining references are not extra independent replications.
- One seed and three overlapping training folds do not establish population-wide thresholds.
- Six PCA inputs and synthetic noise are explicit modeling choices. No hardware execution,
  quantum superiority or certified deletion is claimed.

**References:** Malik et al., *Distribution-Guided and Constrained Quantum Machine
Unlearning*, arXiv:2601.04413v2; Chen and Zhang, *Superior resilience to poisoning and
amenability to unlearning in quantum machine learning*, doi:10.1038/s41467-026-70420-4.
The encoding adaptation, poisoning protocol and mechanism controls above are our
study choices, not claims of exact reproduction of either paper.
""")
markdown("""
### 10.3 Continue the selected study
Keep FORCE_NEW_STUDY=False to reuse compatible completed models. After restarting,
use the same project directory and Run All. Saved review never trains missing models.
For deliberate execution, restart the kernel and set SAVED_RESULTS_ONLY=False.
An unfinished optimizer needs its original source/environment/execution to resume.
""")
code("""
display(workflow.resume_check(PROJECT_ROOT, state))
print("Completed model bundles remain cached under:", PROJECT_ROOT / "results/runs")
""")


def main():
    for number, cell in enumerate(cells):
        cell["id"] = f"fresh-study-{number:03d}"
    notebook = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"}},
        "nbformat": 4, "nbformat_minor": 5}
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools.add_fashion_notebook import add_fashion_cells
    add_fashion_cells(notebook)
    destination = Path(__file__).resolve().parents[1] / "main_project.ipynb"
    destination.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(notebook['cells'])} unexecuted notebook cells: {destination}")


if __name__ == "__main__":
    main()
