# Distribution-guided quantum unlearning under low-rate poisoning

The research question is: **At what levels of training-data poisoning, if any, does distribution-guided quantum machine unlearning begin to lose effectiveness, and which components contribute to any observed degradation?** Robustness and an undetected threshold are valid outcomes.

`main_project.ipynb` is the single entry point for execution, tables, figures and interpretation. It uses numbered research steps and short cells. Reusable code belongs under `src/`. Sections 1–10 preserve the MNIST study; Section 11 reviews Fashion-MNIST, and Section 12 displays both datasets separately.

## Project layout

```text
main_project.ipynb       Execute or review the selected study
README.md               Setup, protocol and execution instructions
requirements.txt        Reproducible dependencies
src/
  study_protocol.py     Canonical settings and realized fit counts
  updated_workflow.py   Stage selection, resume checks and portable review
  fresh_study.py        Originals, retained retraining and default unlearning
  ablations.py          One-factor alpha/lambda/beta sweeps
  mechanism_study.py    Separate target and anchor teacher controls
  noise_study.py        Fixed-weight synthetic noise evaluation
  noisy_training.py     Training and unlearning under noise
  execution_setup.py    Bounded device checks and numerical compatibility
  data/                 Loading, memberships, preprocessing and poisoning
  models/               Circuit, classical baselines, Aer and noisy execution
  unlearning/           Frozen references, targets and objective
  evaluation/           Verified numeric loading, tables, plots and exports
tools/                  Notebook builder, progress observer and noisy workers
tests/                  Synthetic software checks
data/raw/               Verified original MNIST archive
data/splits/            Exact memberships
data/annotated/         Poisoned arrays, labels, IDs and annotations
results/                Model bundles, stage indexes and analysis outputs
Relevant_Papers/         Research references
report/                 Report material
```

`data/development_exclusions.json` lists development records excluded from this study.

## Setup and paths

Use Python 3.12 with `requirements.txt`, select that environment's notebook kernel, and open the notebook from this project directory. Installation is explicit. All active data, model and study links are relative to the project root, so the directory can be moved between machines.

Saved model manifests retain their original source, backend, device, environment and checksums. A current review is recorded separately under `results/reviews/`. Loading a saved result does not change where or how its model was trained.

## Review saved results

The default is `SAVED_RESULTS_ONLY=True`, with all training, download and force flags disabled. Restore the selected study's `results/` and `data/` artifacts under their original relative paths. Retain `results/updated_studies/latest.json` and its linked study index. Do not replace current source with archived training code.

Restart Kernel and Run All verifies and loads saved numeric outputs. It does not fit PCA, train, resume optimizers, download MNIST, or generate replacement predictions on a cache miss. Missing or incompatible required artifacts stop review. Missing experimental scores are never invented. A matching partial parameter sweep can be reviewed with explicit coverage; it remains unfinished and is never published as a completed stage. Other incomplete stages are shown as unavailable.

The selected saved study is `results/updated_studies/7295ca8b1f37e7e1/study.json`, linked to primary index `results/fresh_studies/217dfd7af31aff95/study.json`. All 285 primary fits, 972 nondefault ablations and 285 noisy fits have verified full model bundles, including final Adam/RNG checkpoints. Primary fits and the first 186 ablations used CPU Aer. Selected GPU ablations retain their recorded three-worker or six-worker Aer execution on Tesla T4. Noisy fits used the validated PyTorch FP64 exact-density engine on Tesla T4. Original source, environment, device, weights and artifact identities are preserved.

| Verified quantum fits | Available | Planned | Remaining |
|---|---:|---:|---:|
| Noiseless primary | 285 | 285 | 0 |
| Nondefault parameter ablations | 972 | 972 | 0 |
| Target/anchor controls | 0 | 36 | 36 |
| Noisy training/unlearning | 285 | 285 | 0 |
| **Total** | **1,542** | **1,578** | **36** |

`results/ablations/review_selection.json` selects the checksum-bound, read-only view `results/ablations/review_e2334a7cac99d8c2/study.json`. It preserves the previous 743 selected outcomes and appends the final 229 beta configurations from the completed `8f88f936614ea7f4` export. Its source-index snapshots retain their original completion flags. The derived view has no single training-execution identity and keeps `review_only=True` and `complete=False`; its verified configuration coverage is nevertheless 972/972. Every model keeps its original manifest and checkpoint.

| Parameter | Verified fits | Planned | Remaining |
|---|---:|---:|---:|
| Alpha | 324 | 324 | 0 |
| Lambda | 243 | 243 | 0 |
| Beta | 405 | 405 | 0 |

Beta coverage is 81 fits at each of .25, .5, .75, 2 and 4. Default guided and uniform models reuse the primary fits and do not inflate the ablation count. The latest import excludes 743 overlapping attempts from extra statistical weight. Previous outcomes are preserved rather than selected by which attempt performed better.

Earlier numeric-only exports remain under `results/ablation_reviews/` and are bypassed when the selected full-bundle index contains their exact runs. All displayed outcomes now have full checkpoints. The old missing-export CSV is replaced with an empty, current table; pending fits remain visible in the coverage table. The notebook loads verified numeric outputs, shows available fold counts and exports tables and figures without fitting, simulation or replacement predictions. Local review retains actual training provenance.

The completed noisy index is `results/noisy_training/95e65142cfa0e945/study.json`: 123 supervised/retraining fits, 162 guided/uniform fits, 81 frozen teachers and 570 additional deployment-prediction files. It covers every unique primary condition across all three folds at combined gate/readout noise p=.01. Both training regimes are evaluated under matched ideal and noisy deployment. Fixed-weight noise sweeps across multiple noise profiles are a separate, absent stage. The 36 target/anchor controls remain unexecuted. The separate execution copy is unchanged; local review reuses saved artifacts with every training flag disabled.

Tables and PNG/PDF figures are written under `results/updated_studies/<id>/analysis/`. The notebook displays the circuit, poisoning examples, PCA diagnostics, primary outcomes, paired poisoning effects, parameter ablations, mechanism controls, fixed-weight noise and noisy-training outcomes. Verified CSV caches avoid rereading thousands of raw predictions in later reviews.

## Fashion-MNIST saved results alongside MNIST

Fashion-MNIST has a separate checksum-bound selection at
`results/datasets/fashion_mnist/selection.json`. It does not replace the MNIST
master, model bundles or ablation selection. Its original master is
`results/updated_studies/fashion_mnist/classes_0_1_6_two_attacks_v4/88253d0d4942f653/study.json`.
Models retain their recorded relative paths under `results/runs/`; raw images,
memberships and annotated inputs retain their paths under `data/`.

The verified Fashion archive supplies **246 primary fits, 972 nondefault parameter
ablations, 36 teacher controls and six completed noisy supervised/retraining fits**:
**1,260 of 1,500 planned fits**. The remaining 240 noisy fits are not available in
this download. No noisy unlearning/deployment results are substituted or generated.
Six unfinished noisy starts are retained as recovery-only bytes under the import
audit. The original partial noisy index keeps `complete=False`.

Original Fashion labels 0/1/6 map to model labels 0/1/2: retain T-shirt/top and
Trouser, forget every original Shirt. Label flipping changes selected Shirts to
T-shirt/top; randomization replaces selected Shirt inputs while preserving labels.
The same selected Shirt IDs are used for both attacks at a matched fold/rate.
Retraining removes all true Shirts, including relabeled ones, allowing one retained
reference per fold in each training regime. MNIST instead flips 0 to 2 and removes
observed-label-2 records. State these protocol differences in cross-dataset claims;
the notebook keeps their fold statistics separate.

Fashion tables and PNG/PDF figures are exported to
`results/datasets/fashion_mnist/analysis/`. Separate-dataset comparison tables and
figures are exported to `results/datasets/comparison/analysis/`. Root saved review
does not train missing Fashion fits. The separately running `Colab/` execution
copy remains unchanged. Actual noiseless training used GPU Aer; the six completed
noisy models used the PyTorch FP64 exact-density engine on Tesla T4.

## Execute or resume the MNIST study

To execute deliberately, restart the kernel and set `SAVED_RESULTS_ONLY=False`. The five stage flags then enable primary training, parameter ablations, mechanism controls, noisy training and fixed-weight noise evaluation. Disable individual stage flags to defer them. MNIST downloads require an enabled download flag and a missing raw archive.

Keep `FORCE_NEW_STUDY=False` for ordinary continuation. The startup table distinguishes complete, unfinished and not-started stages. Completed compatible models are verified and reused; only remaining problems are fitted. Source/settings changes, a missing study pointer or incompatible unfinished execution stop continuation instead of silently starting again. `FORCE_NEW_STUDY=True` deliberately creates a separate attempt. Preserve the same project's `results/` and `data/splits/` between sessions.

After each model finishes fitting, its full checkpoint is saved and verified before its final artifact bundle is marked complete. Intermediate Adam/RNG updates stay on runtime-local storage. An interrupt can reuse that state while it remains available; after runtime loss, an unfinished model may restart. Completed models remain cached. Independent optimizers retain separate weights, moments, RNG streams and checkpoints.

Normal training and parameter ablations use **Aer exact statevector expectations**, independent optimizer workers and one shared Aer service. Imported ablation manifests record their actual three-worker or six-worker execution. A bounded synthetic benchmark selects a verified CPU/GPU configuration. Standard Aer can expose CPU only; a physical GPU alone does not establish Aer GPU support. Execution settings remain pinned for strict continuation.

Noisy training and unlearning use **PyTorch FP64 exact density evolution/autodiff**, with six independent optimizer workers sharing one persistent process. Bounded model batching is selected for available GPU memory. Actual production probabilities, all 72 gradients, the anchored objective and independent-model batching are checked numerically against Aer. `TORCH_DEVICE="GPU"` requires CUDA-enabled PyTorch; select CPU explicitly when appropriate. Saved review imports no PyTorch. Fixed-weight noise evaluation uses Aer.

## Registered protocol

- Seed **6304**; **999 MNIST images**, 333 per digit 0/1/2; **three stratified outer folds** and 20% inner validation. Per fold: 532 train, 134 validation and 333 test images. Development-record IDs are excluded.
- Divide pixels by 255, normalize each record to unit L2 norm, fit **six PCA components on training data only**, then training-fitted clipped `[0, pi]` scaling. Retained-data retraining fits its own preprocessing.
- Six qubits and six encoded features, two reuploads and three ansatz repeats: **72 nominal parameters and 56 CX gates**. This explicitly adapts Malik et al.'s four-input encoding. Readouts are Z expectations on qubits 3/4/5 followed by the existing softmax.
- Gold reference: clean three-class training. Retain digits 0/1 and forget observed label 2. Retraining removes exact observed-label-2 records, including flipped zeros. Guided/uniform start from the same original weights and freeze its representation and teachers.
- Label flipping changes selected digit-0 observed labels to 2. Feature randomization replaces selected digit-2 full vectors with independent normalized real Gaussian vectors, preserving label 2 and signed entries. Validation/test remain clean.
- Eligible-class percentages: **0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 9, 10**. Counts are rounded down. Identical record selections share fits. Requested and realized eligible-class/whole-training fractions are recorded.
- Supervised training: 300 updates, batch 10. Unlearning: 100 updates. Aer gradients shift expectations before the classical cross-entropy chain rule.
- Guided defaults: alpha=1, lambda=.01, beta=1, anchor fraction=.25. One frozen global forget target; uniform target `(0.5, 0.5, 0)`.
- OFAT alpha `[0,.5,1,2,4]`, lambda `[0,.001,.01,.1]`, beta `[.25,.5,.75,1,2,4]`, across every distinct condition for both attacks/all folds. Defaults/uniform are reused. No Cartesian grid.
- Target/anchor teacher controls at 1/5/10%, both attacks/all folds. Replace only one teacher component with same-fold clean-teacher predictions on exact matched training IDs. Parent weights, representation, memberships, parameter anchor and budgets stay fixed.
- Fixed-weight noise: zero plus five synthetic channel families at p=.001/.005/.01/.02, exact density probabilities and separate 2048-shot readouts.
- Noisy optimization: combined gate/readout p=.01, joint two-qubit strength .02, all unique primary conditions/folds. Recompute and freeze noisy teachers before unlearning.

| Planned quantum fits | Count |
|---|---:|
| Noiseless originals, retained retraining, default guided/uniform | 285 |
| Nondefault guided parameter ablations | 972 |
| Target/anchor mechanism controls | 36 |
| Noisy originals, retained retraining, default guided/uniform | 285 |
| **Total** | **1,578** |

Counts are planned, calculated from realized memberships. Classical baselines and fixed-weight prediction jobs are separate. Parameter sweeps use noiseless Aer; noisy optimization uses default unlearning parameters.

Report retained accuracy, digit-wise recall, forgotten confidence, retraining KL, targets, paired effects, resources and completed coverage together. Three folds/one seed describe fold variability. Aliases/shared references are not independent replications. Behavioral forgetting is not certified deletion; synthetic noise is not calibrated hardware evidence; quantum superiority is not assumed.

## Planned extensions

- Complete the remaining Fashion-MNIST noisy fits in its original execution environment, then reassess trends alongside the preserved MNIST results. Current imported Fashion coverage and protocol differences are recorded above.
- Explore **[FaLW](https://arxiv.org/abs/2601.18650v2)** as a candidate adaptation for **instance-level unlearning**. Start with a feasibility pilot and compare with retraining after removing the exact requested records. Expand only if pilot outcomes are plausible and reproducible. FaLW remains unimplemented. Instance-level evaluation must preserve other examples from the same classes rather than seek whole-class suppression.

These extensions do not change the registered MNIST protocol, current fit counts, or saved checkpoints. The presentation is finished; further slide updates are out of scope.

## Software checks

Run `python -X utf8 -B -m unittest discover -s tests -v`. Tests use synthetic data and temporary directories. Optional production noisy-worker checks select an existing PyTorch interpreter with `QML_TORCH_TEST_PYTHON` and `QML_TORCH_TEST_DEVICE`. These checks do not execute the research experiment or generate research findings.
