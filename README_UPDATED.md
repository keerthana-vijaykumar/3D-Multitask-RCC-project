# Updated four-task renal CT study

This protocol uses the updated 210-row clinical CSV and selects 183 RCC cases: 143 clear-cell, 21 papillary and 19 chromophobe. Historical experiments remain under `outputs/runs/renal_main_01` and `outputs/probes/renal_unest_frozen_01`. Every new artifact goes under `outputs/updated_four_task`.

## Clinical definitions

| Endpoint | Class counts | Masked labels |
|---|---|---|
| Histology | clear-cell 143; papillary 21; chromophobe 19 | 0 |
| WHO/ISUP grade | low (1–2) 113; high (3–4) 51 | 19 chromophobe |
| Necrosis | absent 137; present 41 | 5 unknown malignant cases |
| T-stage | pT1–2 138; pT3–4 45 | 0 |

The original KiTS metadata confirms that 18 stage-zero patients are benign, and that five selected malignant cases have missing necrosis. Consequently, the initial statement that all 23 missing necrosis labels are benign does not match the source. Missing values remain masked. WHO/ISUP grade is used for clear-cell and papillary RCC, and never assigned to chromophobe. Original metadata, exact missing IDs and exclusions are saved in the cohort audits. Grading guidance: [EAU](https://uroweb.org/guidelines/renal-cell-carcinoma/chapter/epidemiology-aetiology-and-pathology); coding source: [KiTS JSON](https://github.com/neheller/kits19/blob/master/data/kits.json).

Primary clinical features are age, BMI, radiographic size, sex and smoking history. Confirm their intended preoperative availability in any future dataset. Ischemia time is excluded from every primary/preoperative model. A separately labeled exploratory postoperative arm adds measured ischemia minutes, missingness and non-applicability status. All imputation, category encoding and scaling fit training patients only.

## One-command run on a GPU server

Put `data.zip` (or an unzipped `data/` folder) and the clinical CSV in the project folder, then:

```bash
mkdir -p logs && bash run_all.sh 2>&1 | tee -a logs/run_all.log
```

Use `tmux` or `screen` so a dropped connection does not stop it. The script unzips the data, installs the packages while keeping the installed PyTorch, tests the GPU, sets up the inputs (`scripts/setup_inputs.py`), downloads the UNEST weights, prepares the patients, and runs the original and improved training. It prints `GPU OK`, `Scans found: N of 183` and, at the end, `ALL DONE`.

If something is wrong it prints `STOP:` with the reason: no data, no clinical CSV or several different ones, more than 5 patients without scans, or fewer than 175 patients ready. Fix that and run the same command again; finished steps are reused and training resumes. Do not run two copies at once.

Scans are read from `case_XXXXX/imaging.nii.gz` and `segmentation.nii.gz`, or from `KiTS-XXXXX` DICOM folders with exactly one arterial and one segmentation series, up to 5 levels below `data/`. An existing `outputs/dataset_manifest.csv` is backed up before it is replaced.

On CUDA, `MaxPool3d` has no deterministic backward pass, so GPU runs warn about it and repeated runs can differ slightly. CPU results are unchanged.

## VS Code setup and execution

Open this directory as the VS Code workspace, select a Python interpreter, then use the integrated terminal:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-transfer.txt
python -m unittest discover -s tests -v
python -m scripts.prepare_updated --config configs/updated_four_task.yaml
python -m scripts.train_updated --config configs/updated_four_task.yaml
```

Use Python 3.11 or newer. `requirements-transfer.txt` pins `torch>=2.8,<2.16` with `monai==1.6.2`: torch 2.16 removed `torch.jit.interface`, which monai 1.6.2 still uses, so with torch 2.16 monai cannot be imported and UNEST cannot load.

Tests run without the clinical CSV. When `clinical/C4KC-KiTS_Clinical-Data-updated.csv` is absent they use a synthetic, made-up clinical table (`tests/synthetic_clinical.py`) and skip the real-cohort count check; with the CSV present the real counts are checked too.

`configs/multitask.yaml` and `configs/single_task.yaml` were removed: they were byte-identical copies of `configs/config.yaml` and nothing referenced them. Use `--config configs/config.yaml` instead.

The `.yaml` configuration uses JSON syntax, a valid YAML subset. The primary CSV is copied into `clinical/C4KC-KiTS_Clinical-Data-updated.csv`; source data are not edited. CT/mask paths are resolved through the existing patient inventory. If moving machines, update the input paths in a **new** configuration before preparing data.

The official renal UNEST checkpoint is already available in `pretrained/renal_unest`. On a fresh installation, use the existing downloader:

```bash
python -m scripts.download_renal_unest --help
```

Checkpoint SHA-256: `8928e88771d31945c51d1b302a8448825e6f9861a543a6e1023acb9576840962`. Loading verifies the complete official network strictly, then retains its encoder. The bundle documents ImageVU RenalSeg training data; patient-level overlap cannot independently be established from its public provenance. No KiTS pathology-label pretraining is claimed.

For an interrupted suite, use the identical configuration:

```bash
python -m scripts.train_updated --config configs/updated_four_task.yaml --resume
```

Completed fits are retained; the latest optimizer/model/RNG state resumes incomplete fits. Configuration and clinical/split hashes must match. Never start a second process against the same run. Stop the active process before resuming. Changing labels, preprocessing, folds, loss or training budget requires a new output directory/run configuration.

## Preprocessing and QC

The pipeline checks canonical patient IDs, original arterial/SEG identity for recovered cache pairs, image/mask dimensions, affine geometry, spacing, mask labels, intensity plausibility and tumor coverage. Volumes are canonicalized, resampled to 2 mm, cropped around tumor with 25 mm margins, fitted to 96³, clipped to −175 to 250 HU, normalized, and cached as two channels: CT and a binary tumor mask. Large crops may require isotropic downscaling; per-case effective spacing and geometry are recorded. Source-grid or final-grid border-touching tumors fail eligibility.

KiTS-00015 contains sparse constant −10240 HU background. Its exception is allowed only after normal intensity QC fails, only for border-connected voxels outside kidney/tumor masks, and only if replacing them with air in a QC view leaves the windowed model input exactly unchanged. Original imaging is untouched. Ordinary scans that pass standard QC do not receive this exception. `prepare_updated --refresh` retries failed cases while reusing passing caches whose source size/timestamps match; it regenerates folds and must be used **before** training, not during a run.

Three deterministic realistic augmentation views plus an unmodified view are shared between both architectures. Augmentation applies only to training patients; masks use nearest-neighbor interpolation and transforms that truncate/lose tumor are rejected. Validation/test use view zero only.

## Models and experiment design

- `resnet18`: shared 3D residual encoder with blocks [2,2,2,2], widths 64/128/256/512, group normalization and four heads. CT and tumor mask are encoder input channels. It is newly trained; it is not the old run's small CNN.
- `unest_frozen`: verified pretrained hierarchical renal UNEST encoder, frozen in evaluation mode. Native one-channel CT input is preserved; the separate tumor mask guides fractional tumor/context/global feature pooling at two scales (1,920 features). Four trainable heads use matched clinical fusion. This preserves checkpoint compatibility rather than modifying its first layer.

Default loss is square-root inverse-frequency weighted cross-entropy, with weights fitted from valid training labels only. Missing labels contribute zero to their endpoint. Loss normalization uses valid patient counts across each accumulation window, including partial batches. Four task weights are initially one. Focal loss (`loss: focal`, gamma 1.5) and task weights are configurable for subsequent prespecified comparisons; they are not claimed optimized by this run. AdamW uses LR 1e-4 for ResNet18 and 3e-4 for frozen heads, decay 1e-4, dropout 0.2, batch two accumulated twice, maximum 50 epochs, patience ten. Selection uses validation mean task macro-F1, with validation log-loss as tie breaker; outer-test results never select epochs.

Five fixed patient folds use iterative stratification of observed/missing task labels. For outer fold f, the next fold validates and three train. Each patient receives exactly one outer-test prediction per experiment. The 95-fit queue contains:

| Experiment | Fold fits |
|---|---:|
| Primary joint model and four matched single-task controls, both backbones | 50 |
| Clinical-only joint baseline | 5 |
| No smoking, no explicit mask, imaging only, exploratory postoperative ischemia; both backbones | 40 |

This is **95 model fits over five folds**, not 95-fold cross-validation. Identical preprocessing, patients, head design, augmentation views, maximum epochs and selection rules provide controlled comparisons, but frozen versus trainable encoders differ in optimization, pretraining and capacity. Full CPU execution can be lengthy. Actual timings and resources are recorded, and no final results are claimed before completion.

The no-mask arm removes the ResNet mask channel or replaces UNEST regional pooling with global pooling. Both still use tumor-centered crops: this tests explicit mask guidance, not independence from segmentation. Imaging-only omits all clinical features; no-smoking retains the other preoperative variables. Multitask-minus-single-task comparisons assess sharing; postoperative ischemia remains exploratory and cannot support a preoperative deployment claim.

## Improved stage

After the original suite finishes, `scripts/train_updated.py` runs an improved stage automatically. It leaves the original models, checkpoints, predictions and cohort files untouched and writes only to `outputs/improved_01` (set in `configs/improved.yaml`; `configs/updated_four_task.yaml` is unchanged, so existing runs still resume).

What it does, per task:

- **Tumor features** (`src/tumor_features.py`) from the original CT and mask resampled to 1 mm: volume, maximum diameter, surface area, sphericity, elongation, flatness, kidney contact area and fraction, tumor share of the tumor-bearing kidney, HU mean/SD/percentiles/entropy, low-HU fraction, largest dark region, core-minus-rim HU, and HU and fraction of fat within 10 mm. The kidney label is read from the original mask.
- **UNEST features at 1 mm** (`src/improved_features.py`): overlapping 96³ tiles cover the whole tumor plus 16 mm of context, so large tumors are never shrunk. Encoder features are pooled separately over the tumor and a 10 mm surrounding shell, with overlaps weighted once. Cached per patient; a failure stops the run and names the patient.
- **Models** (`src/improved_models.py`): L2 logistic regression (fixed C = 0.1, set in advance and not tuned on outer folds) on (a) clinical features, (b) clinical + tumor features, (c) whitened PCA-20 of the UNEST features, and averages of these. For every original outer fold, repeated stratified inner CV on the outer-training patients picks the model; clinical is kept unless another gains at least 0.02 inner AUROC. All imputation, scaling and PCA are fit on training patients only. Argmax predictions, no threshold tuning. `pathologic_size`, `malignant`, `ischemia_time` and all targets are refused as inputs.
- **Comparison** (`src/improved_run.py`): out-of-fold AUROC, macro-F1 and balanced accuracy versus each finished original model (unest_frozen, resnet18, clinical_only; primary multitask) with paired patient-bootstrap 95% CIs. A task says **use improved** only if no metric drops more than 0.01 versus any original *and* its AUROC is higher than the best original's AUROC for that task; otherwise **keep original**.

Commands:

```bash
python -m pip install -r requirements-transfer.txt   # includes scikit-image for the tumor mesh
python -m scripts.train_updated                     # original suite, then the improved stage
python -m scripts.train_updated --resume            # resume the original suite, then the improved stage
python -m scripts.train_updated --improved-only     # finished runs only: skip original training
python -m scripts.train_updated --skip-improved     # original behaviour only
python -m scripts.train_updated --improved-only --no-unest   # improved stage without UNEST tiles
python -m scripts.run_improved [--no-unest]         # same as --improved-only, reading configs/improved.yaml
```

Outputs in `outputs/improved_01`: `tumor_features.csv` (reused only when `tumor_features_provenance.json` shows the same patients, scan files, settings and `tumor_features.py`/`preprocessing.py` code; otherwise recalculated), `unest_cache/`, `oof_predictions.json`, `model_selection.csv` (chosen model and inner-CV AUROC per task and fold), `comparison.csv`, `decisions.json` and `summary.md`, plus:

- `figures/<task>/`: ROC/PR/calibration curves (`curves.png`) and `confusion_matrix.png` for the new model, made with the existing `src/evaluator.py` `figures` function, and `roc_old_vs_new.png` with the new model and every finished original model (positive-class ROC for binary tasks, macro-average one-vs-rest ROC for subtype).
- `importance/<task>_importance.csv` and `.png`: the largest standardized weights of the clinical + tumor logistic regression, averaged over the outer folds (mean, SD over folds; per class for subtype). They show associations in this cohort, not causes.
- `final_models/improved_models.joblib` and `final_models.json`: for new patients, each task's model is chosen by repeated stratified CV over all labelled patients (the outer-fold scores play no part), refit on all of them and saved with its imputers, scalers and PCA. The file is a pickle: load only trusted copies.

Predict a new patient with the saved models; the same QC checks as the original inference run first, and grade is left blank when the subtype (given or predicted) is chromophobe. Without `--improved` the command is unchanged:

```bash
python -m scripts.infer_updated --improved --arterial CT.nii.gz --segmentation MASK.nii.gz --clinical patient.json
python -m scripts.infer_updated --improved path/to/improved_models.joblib --arterial ... --segmentation ... --clinical ...
```

Each prediction also reports the chosen model and that task's section G decision (`keep original` or `use improved`).

The research report now starts with a **final verdict** table: per task, the best finished original model (highest out-of-fold AUROC), the model the new pipeline chose in the outer folds (flagged as "clinical data only, no imaging" when no CT information was used), AUROC and macro-F1 for both, and the new-minus-old differences with paired-bootstrap 95% CIs. "New is better" or "Original is better" is written only when the AUROC-difference CI excludes 0; otherwise "Too close to call" with the side that is slightly ahead. One sentence then gives the number of tasks each model won and the average AUROC of each. Tasks or models without finished results show "No verdict yet" and what is missing; no score is ever filled in. The research report gains section G with old versus new scores per task, 95% CIs and the model to use; until the improved stage has run it says so. If `outputs/improved_01` holds results from an earlier run, section G shows them until the stage is run again.

UNEST tiling costs one encoder pass per tile (one for tumors up to about 64 mm with context, more for larger ones); use a GPU for the full cohort. No improved results are reported yet: this stage has only been tested on synthetic data.

## Status, results and explanations

Current suite status: `outputs/updated_four_task/runs/updated_four_task_01/status.json`.
Console log for the launched background process: `logs/updated_four_task_01_console.log`; PID: `logs/updated_four_task_01.pid`. Keep the computer awake while executing long runs.

- Cohort: `dataset_manifest.csv`, `splits.csv`, `dataset_summary.json`, `dataset_report.md`, `clinical_feature_audit.csv`, `label_applicability_audit.csv`, `imaging_qc_details.json`, `qc_visualizations/` under the new output root.
- Reproducibility: configuration/environment, patient splits, clinical/split/checkpoint hashes, strict loading audit and historical comparison hashes.
- Per fit: `best_model.pt`, `last_model.pt`, fold-fitted transforms, `training_metrics.csv`, curves, `test/metrics.json`, predictions, confusion matrices and ROC/PR plots. `completion.json` certifies that fit finished.
- Aggregate report: `runs/updated_four_task_01/research_report.md`; tables include only groups with all five completed folds. `performance_summary.csv`, `per_class_metrics.csv`, `fold_metrics.csv`, `cv_summary.csv` (fold count/mean/SD), `model_comparison.csv`, `feature_ablation_comparison.csv` and historical descriptive differences update as groups complete.
- Metrics: macro-F1, balanced accuracy, per-class precision/recall, AUROC, AUPRC, sensitivity/specificity, calibration and log-loss. Grade/necrosis use valid labels only. Patient bootstrap intervals and paired differences are generated at final completion; these hold fitted models fixed and omit training variability. Endpoints/ablations are exploratory without multiplicity correction.
- Grad-CAM: after primary fold zero, each backbone generates model-grid maps and overlays for an actual test case, with tumor/boundary/kidney attention fractions and physician-review status pending. Failures are explicitly recorded. Attention maps alone cannot establish feature relevance or causation.

Refresh a report manually:

```bash
python -m scripts.report_updated
# Once appropriate, recompute patient bootstrap intervals:
python -m scripts.report_updated --bootstrap
```

New-image inference accepts trusted project checkpoints, a CT/segmentation pair and a JSON dictionary of clinical features:

```bash
python -m scripts.infer_updated --help
```

Grade predictions are conditional on clear-cell/papillary histology and suppressed when supplied or predicted subtype is chromophobe. Model probabilities are research outputs, not clinically validated decisions.

The prior and updated cohorts, subtype classes and stage definitions differ, so historical absolute differences are descriptive. Improvement cannot be causally assigned to label refinement or architecture. Choosing partial versus radical nephrectomy requires separate clinical utility validation, renal function/anatomy/comorbidity data and external/prospective assessment.
