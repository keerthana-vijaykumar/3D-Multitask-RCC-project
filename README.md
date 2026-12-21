# Segmentation-guided renal CT multitask research

**Repository contents:** This repository distributes project code, configurations, tests and documentation. Clinical CSVs, CT/segmentation data, pretrained weights, trained checkpoints, logs, patient-level predictions and generated plots are not included. References to `outputs/` and `plots/` describe locally generated artifacts, not bundled files. Supply the authorized study inputs and follow [README_UPDATED.md](README_UPDATED.md) to reproduce the updated workflow. For Excel plot exports, install `python -m pip install -r requirements-plotting.txt`. Third-party renal UNEST source retains its license under `src/vendor/renal_unest/LICENSE`.

> **Updated four-task protocol:** See [README_UPDATED.md](README_UPDATED.md) for the new 183-patient cohort, masked grade/necrosis labels, ResNet18 and frozen UNEST experiments. The sections below describe the preserved historical study.

This project tests whether a shared 3D arterial CT + segmentation + preoperative clinical model predicts **pathologic T-stage, histologic subtype and tumor necrosis** better than equivalent separate models. T-stage is never interpreted as grade. ISUP grade is reported separately and excluded from inputs.

The supplied cohort has 210 clinical rows and 11 columns. Raw DICOM discovery found 210 patient directories with arterial and segmentation series, 108 with noncontrast and 93 with late series. There are 209 converted pairs. Necrosis is missing for 23 patients, so the complete-case cohort is at most 187 before imaging QC. Full QC retained **186 modeling patients** (207 immediate image-QC passes, two fallback passes, one image exclusion and 23 missing-target exclusions). See `outputs/dataset_summary.json` and `outputs/data_discovery.md` for details. No labels are merged or silently discarded. Four histology classes have one patient each; five-fold class coverage and reliable class-specific estimation are impossible for those classes.

## Installation

Python 3.10+ is required (3.11 recommended). From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Or use `conda env create -f environment.yml` and `conda activate renal-multitask`. Select the appropriate PyTorch build for the training machine. AMP is enabled only for CUDA. CPU execution is supported; complete 3D cross-validation can be lengthy. MONAI is not needed: volumetric IO, geometry and interpolation use pydicom/nibabel/SciPy.

`requirements.txt` defines compatible ranges. Every executed environment is recorded with exact installed package versions in `outputs/environment.json` and each run's environment file. `outputs/installed_packages.txt` records the development environment; recreate the recommended environment instead of assuming that snapshot is portable across platforms.

## Data organization and identifiers

Default paths reflect the inspected data, not a guessed layout:

```text
C4KC-KiTS_Clinical-Data_Version-1 (1).csv
data/
  manifest-1592488683281/C4KC-KiTS/
    KiTS-00000/<study>/<series>/*.dcm
  kits19/
    case_00000/imaging.nii.gz
    case_00000/segmentation.nii.gz
    case_00000/conversion.json
```

All paths are configurable and resolved relative to the working directory. Run commands from the project root. Raw series numbers and study names vary; `SeriesDescription`, modality, series UID and SEG references determine eligibility. `KiTS-00000` maps to `case_00000` by parsed ID, never clinical row position. Noncontrast and late scans are inventoried but never loaded as training CT.

Existing conversion provenance must identify the selected arterial SeriesInstanceUID and source SEG. Raw headers establish slice geometry, ordering, spacing, frame of reference and segmentation source linkage. Cached voxel arrays receive full volumetric QC. This is **not a bitwise raw-to-cache pixel audit**; conversion provenance remains an explicit limitation. Missing or failed caches invoke raw CT/DICOM SEG conversion. Raw SEG labels are interpreted using Kidney/Mass semantics; no missing scan is fabricated. DICOM CT slices must have regular physical positions and consistent geometry. Raw recovery does not support arbitrary enhanced multiframe CT or arbitrary SEG geometry; unsupported inputs are logged and excluded.

## Clinical feature audit and target policy

Included covariates are `age_at_nephrectomy`, `gender`, `body_mass_index`, and `radiographic_size`. Age at surgery approximates age at prediction; confirm that assumption for a future prospective cohort. Pathologic size and ISUP grade are postoperative; malignancy leaks histology; patient ID is only for matching. Unknown columns are excluded until their preoperative availability is established. The audit contains one classification and reason for every column.

All three labels must be present to enter the shared comparison cohort. Missing targets are never imputed. This makes all four models directly comparable but may introduce complete-case selection bias. T-stage `0` is retained verbatim; its meaning must be confirmed before ordinal analysis. T-stage is treated as categorical, so no ordinal stage error is reported. Segmentation must itself be available at preoperative inference; expert review of mask provenance is required.

Numeric median imputation and standardization, categorical missing handling and one-hot encoding are fitted only on training patients. Unknown validation/inference categories are ignored. Class weights use training labels only; absent training classes receive neutral weight and are reported through split counts. Global target names define the output schema without borrowing class frequencies from held-out data.

## QC and inspection

```bash
python run_qc.py --config configs/config.yaml
python -m scripts.inspect_dataset --config configs/config.yaml
python -m scripts.prepare_dataset --config configs/config.yaml
# Optional deterministic preprocessing cache:
python -m scripts.prepare_dataset --config configs/config.yaml --cache
```

QC checks 3D shape, finite values, spacing, affine/orientation, plausible HU, constant slices, mask labels, tumor volume and body overlap. Physical CT/mask affine equality checks shape, spacing, origin and direction simultaneously. Thresholds are configurable heuristics, not an automated certification of clinical image quality. A mask lying in the wrong kidney could still pass body-overlap checks; inspect the montages.

Fallback re-reads metadata, re-tests only confirmed arterial candidates, sorts by projected ImagePositionPatient, deduplicates repeated identical SOP instances, checks UID/frame linkage and decodes raw DICOM SEG. Conflicting slices at the same position are excluded. Orientation is normalized; nearest-neighbor mask resampling is allowed only in physical space with retained-volume and body-overlap checks. Multiple valid candidate pairs remain ambiguous and are excluded. Additional naming patterns can be added conservatively in `series_finder.py`; phase uncertainty must never trigger phase substitution.

`--limit N` is a discovery/debug option that marks QC as partial. Training refuses partial QC; rerun full QC before preparing experiments. QC restarts overwrite the primary cohort artifacts; use a separate output directory for a different cohort/config. The partial manifest is saved incrementally if processing is interrupted. Full skip/fallback logs are finalized on successful completion.

```bash
python visualize.py --arterial data/kits19/case_00000/imaging.nii.gz \
  --segmentation data/kits19/case_00000/segmentation.nii.gz \
  --output outputs/qc_visualizations/KiTS-00000/manual.png
```

Montages contain three orthogonal CT planes, three overlays, a tumor-centered crop and a 3D tumor point cloud. They are saved once during inspection/debug, never during every epoch. Default soft-tissue windows can be changed in the visualization utility.

## Preprocessing and architecture

Images are normalized to RAS physical space, cropped around label-2 tumor with a configurable contextual margin, resampled at configurable spacing, HU-clipped and normalized. CT uses linear interpolation; masks always use nearest neighbor. The entire context crop is fitted isotropically into the fixed padded grid when necessary. This may lower effective resolution for large tumors; each cache sidecar records the fit factor and effective spacing, crop origin and padding. No OOM retry silently changes resolution.

Default input is two channels: CT and kidney/tumor mask. Four compact residual 3D blocks use group normalization, followed by global average pooling. A clinical MLP and concatenation feed fusion and task-specific heads. Both tumor signal and surrounding context remain available. This is a compact research backbone, not a pretrained foundation model. Loss is class-weighted cross entropy with configurable task multipliers, initially all 1. Training applies small paired spatial rotations/scaling/translations and CT-only intensity/noise augmentation. No laterality flips are used.

## Sanity checks and full experiments

```bash
python train.py --config configs/config.yaml --sanity-check
# Executes sanity checks, all five outer folds for each of four models,
# paired OOF comparison and report generation:
python -m scripts.run_experiment --config configs/config.yaml --run-id renal_main_01
```

The sanity mode loads real training-pool patients, prints IDs/encoded labels and transformed covariates, saves alignment montages, executes forward/backward passes and verifies loss reduction on two patients with dropout disabled. Full training refuses to run without a passing sanity artifact for the current manifest and model/preprocessing settings. Expert visual review of alignment and tumor location remains necessary. Automated anatomical checks cannot replace that review.

Each outer fold is tested once. The next fold serves as inner validation for checkpoint selection and early stopping; the other three folds train the model (approximately 60/20/20). This is an outer cross-validation design with a fixed inner validation fold, not a full hyperparameter-search inner CV. Patient assignments are fixed using deterministic greedy marginal multilabel balancing. Rare classes remain and may be missing from training or test folds; `split_audit.json` reports every such limitation. No independent/external test set is invented.

All four model types use identical folds, crop settings, augmentation, backbone family, covariates and optimizer settings. Checkpoint selection is mean validation macro F1 over active tasks. That gives each single-task model its own task's selection metric and the joint model a composite. No outer-test score selects a checkpoint.

Individual commands:

```bash
python train.py --task multitask --fold 0 --run-id renal_main_01
python train.py --task pathology_t_stage --all-folds --run-id renal_main_01
python train.py --task tumor_histologic_subtype --all-folds --run-id renal_main_01
python train.py --task tumor_necrosis --all-folds --run-id renal_main_01
python -m scripts.train_multitask --run-id renal_main_01
python -m scripts.train_single_tasks --run-id renal_main_01
python train.py --task multitask --fold 0 \
  --resume outputs/runs/renal_main_01/multitask/fold_0/last_model.pt
```

Use either the orchestration command or individual commands, not both on an existing completed run. Existing run directories are protected from overwrite. Resume must match configuration, task, fold and split hash and restores optimizer, AMP scaler, Python/NumPy/Torch/CUDA RNG and loader-generator states. Deterministic epoch-boundary resume is intended with the default zero workers; arbitrary mid-epoch recovery is not supported. Only load trusted checkpoint files because they include fitted Python transformers.

Tune ROI, batch size, workers, AMP and gradient accumulation in config. OOM logs include patient IDs and tensor shape and stops the run; resolution is never silently reduced after OOM. Runs save best and last checkpoints inside their own fold directory, avoiding a shared ambiguous `best_model.pt`.

## Evaluation and comparison

```bash
python evaluate.py \
  --checkpoint outputs/runs/renal_main_01/multitask/fold_0/best_model.pt \
  --output outputs/metrics/fold_0
python -m scripts.compare_models \
  --multitask-root outputs/runs/renal_main_01 \
  --single-root outputs/runs/renal_main_01 \
  --output outputs/metrics/comparison --bootstrap-samples 1000
python -m scripts.generate_report --comparison outputs/metrics/comparison/model_comparison.csv
```

Metrics include accuracy, balanced accuracy, macro/weighted F1, macro precision/recall, per-class precision/recall/F1/specificity, OVR AUROC/AUPRC, confusion matrices, log loss and multiclass Brier score. Necrosis additionally reports `true`-positive AUROC/AUPRC, sensitivity and specificity. Summary AUROC/AUPRC are macro OVR. Undefined per-class metrics are JSON null with explicit class coverage, never a fabricated zero. Macro F1 uses the fixed full label vocabulary, including absent classes.

Comparison requires every outer fold, one OOF prediction per patient, identical patients, labels, configurations and folds. It bootstraps the same patient indexes for multitask-minus-single-task differences in AUROC, AUPRC, F1, balanced accuracy and accuracy, saving percentile 95% intervals and valid replicate counts. For macro AUROC/PR a replicate losing an original class is omitted so the class set does not change silently. Singleton labels can sharply reduce valid replicates. These fixed-model bootstrap intervals do not capture all model-fitting uncertainty. Multiple endpoints remain exploratory. A small positive point estimate does not establish superiority; external validation is required.

## Ablations

Set `training.ablation` to `multimodal`, `imaging_only`, `clinical_only`, `ct_only`, or `tumor_roi`. Keep the cohort/splits, seed and optimizer settings fixed; use separate output/log directories and repeat QC/sanity checks for each configuration. `ct_only` zeros the guidance channel but still uses the segmentation-defined crop; it tests channel guidance, not independence from segmentation. `tumor_roi` removes CT outside the tumor within the same crop. `multimodal` preserves context. These options support the requested mechanistic comparisons, but no ablation benefit is claimed before experiments run. The strict multitask-vs-single-task comparison command compares models within the same ablation; cross-ablation results can be compared from OOF metric artifacts using their patient IDs.

## New-patient inference

Provide preoperative covariates in a JSON object:

```json
{"age_at_nephrectomy": 60, "gender": "female", "body_mass_index": 27.5, "radiographic_size": 4.2}
```

```bash
python infer.py --arterial /path/to/arterial_series \
  --segmentation /path/to/segmentation_series \
  --clinical /path/to/clinical.json \
  --checkpoint outputs/runs/renal_main_01/multitask/fold_0/best_model.pt \
  --output outputs/prediction.json
```

Arterial/mask paths may instead be NIfTI files in compatible physical space. DICOM metadata must explicitly identify arterial CT. A supplied NIfTI filename cannot prove contrast phase: the caller must establish arterial provenance for new images. Inference performs image QC and uses the checkpoint's saved feature transformer, label vocabulary and preprocessing. It returns each active task's label and class-probability dictionary. A single-task checkpoint returns only that task. No clinical recommendation is generated.

Optional explainability:

```bash
python -m scripts.explain --arterial /path/to/arterial.nii.gz \
  --segmentation /path/to/mask.nii.gz --clinical /path/to/clinical.json \
  --checkpoint /path/to/best_model.pt --task pathology_t_stage \
  --output outputs/explainability/example
```

Input saliency is saved as a model-grid array and CT/mask overlay. It can highlight tumor, boundary, kidney or irrelevant context, but is not evidence of causal or clinically valid attention. It is explicitly not registered to the original scan grid.

## Output inventory

- `outputs/initial_discovery.json`, `discovered_series.csv`, `data_discovery.md`: initial clinical/matching findings and the completed discovery audit.
- `outputs/clinical_feature_audit.csv`: one decision and reason for every clinical column.
- `outputs/dataset_manifest.csv`: all clinical/imaging IDs, source paths, phase availability, QC/fallback status, eligibility, labels, fold and exclusion reason. Excluded cases have fold -1.
- `outputs/dataset_manifest.partial.csv`: incremental QC progress; not a training input.
- `outputs/dataset_summary.json`, `clinical_summary.csv`, `dataset_report.md`: clinical distributions/missingness and image statistics.
- `outputs/series_inventory.csv`, `imaging_qc_details.json`, `imaging_statistics.csv`, `segmentation_semantics_audit.json`, `qc_provenance.json`: raw-series metadata, per-patient image QC/geometry, mask semantics and cohort/config provenance.
- `outputs/qc_visualizations/<patient_id>/`: eight-view QC and sanity montages.
- `outputs/recovered/<patient_id>/`: raw-DICOM fallback results.
- `outputs/splits.csv`, `split_audit.json`: fixed folds, class coverage and stratification warnings.
- `outputs/preprocessed/`: deterministic arrays and geometry/resolution sidecars; source size/mtime and config key the cache. Keep source imaging immutable. Recreate cache if code semantics change.
- `outputs/sanity_check.json`: real-patient forward/backward/overfit evidence and manifest hash.
- `outputs/environment.json`, `installed_packages.txt`: software/configuration provenance.
- `outputs/runs/<id>/<model>/fold_<n>/`: configuration, architecture, fitted transformer in checkpoints, environment, partition table, class weights, logs, TensorBoard events, last/best model, test probabilities/metrics/figures and completion marker.
- `outputs/metrics/`: standalone evaluation and paired comparison tables/intervals/curves. The completed main study comparison is in `outputs/runs/renal_main_01/comparison/`.
- `outputs/audit/`: output integrity audit, per-run checkpoint/epoch summary, training-majority baselines and recommended follow-up. Recheck with `python -m scripts.audit_outputs --run-root outputs/runs/renal_main_01`.
- `outputs/explainability/`: optional saliency volumes and overlays.
- `outputs/research_report.md`: cohort, labels, architecture, validation, results status and scientific limitations.
- `logs/qc.log`, `qc_console.log`: primary/fallback QC processing progress.
- `logs/skipped_cases.csv`: exact exclusion stage, status, reason, detail, path and UTC timestamp.
- `logs/fallback_events.csv`: successful fallback recovery and original failure.
- `logs/qc_summary.csv`: immediate passes, fallback passes, exclusions and reason totals.
- `logs/training.log`, `training_metrics.csv`: aggregate run-tagged monitoring; authoritative run logs also live inside each run directory.
- `logs/tests.log`: automated verification output; synthetic tests use temporary directories and never enter scientific reports.
- `checkpoints/`: reserved; actual checkpoints are isolated inside run directories.

Common skip codes: `MISSING_ARTERIAL`, `MISSING_SEGMENTATION`, `MISSING_IMAGING`, `EMPTY_SEGMENTATION`, `EMPTY_TUMOR`, `CT_LOAD_FAILURE`, `SEGMENTATION_LOAD_FAILURE`, `GEOMETRY_MISMATCH`, `INVALID_SPACING`, `INVALID_LABELS`, `IMPLAUSIBLE_HU`, `IMPLAUSIBLE_MASK_VOLUME`, `NONFINITE_VALUES`, `AMBIGUOUS_ARTERIAL_SERIES`, `CORRUPTED_DICOM`, `INSUFFICIENT_SLICES`, `PATIENT_ID_NOT_IN_CLINICAL_TABLE`, `MISSING_TARGET`, `QC_FAILED_AFTER_FALLBACK`. A fallback failure includes original candidate-specific errors in its detailed message. Dataloader failures stop training with patient/path context instead of silently changing folds.

## Reproducibility and interpretation

Python, NumPy, Torch, CUDA and data-split seeds are fixed. Torch deterministic algorithms are enabled; unsupported nondeterministic operations raise errors. Training-sample order and random states are checkpointed. Software versions, device, config, git commit if available and patient partitions are saved. Identical seeds do not guarantee bitwise equivalence across different hardware/software environments.

The previous `renal_main_01` training outputs were deleted at the user's request and a fresh run is being started from epoch 0 with the same configuration and fixed patient folds. QC artifacts and preprocessing caches are retained. Follow progress in `logs/renal_main_01_restart.log`; replacement cross-validation metrics are pending. Small sample size, severe imbalance, internal validation, CT heterogeneity, segmentation availability, missing-target selection and overfitting require cautious interpretation and external validation. Patient artifacts can contain sensitive clinical information; store them within the approved research environment.

## Python file guide

All helper scripts are invoked as `python -m scripts.<name>` from the project root.

| File | Responsibility |
|---|---|
| `evaluate.py` | Re-evaluate a checkpoint only on its recorded outer test patients. |
| `infer.py` | Predict probabilities for a new explicitly supplied arterial CT and segmentation. |
| `run_qc.py` | Run full primary and fallback image QC and clinical audit. |
| `scripts/__init__.py` | Run command-line helpers with python -m scripts.<name>. |
| `scripts/audit_outputs.py` | Verify completed fold artifacts, patient/label consistency, training-only transformations, checkpoint selection and saved metrics without retraining. |
| `scripts/compare_models.py` | Aggregate complete OOF predictions and compute paired patient bootstrap differences. |
| `scripts/explain.py` | Generate optional 3D saliency for a saved task checkpoint. |
| `scripts/generate_report.py` | Generate an evidence report without inventing unrun experimental results. |
| `scripts/inspect_dataset.py` | Summarize QC artifacts and all clinical columns. |
| `scripts/prepare_dataset.py` | Freeze patient folds and optionally populate the volumetric preprocessing cache. |
| `scripts/run_experiment.py` | Run sanity checks, all 20 models, paired comparison and final reporting. |
| `scripts/train_multitask.py` | Run all outer folds of the joint model. |
| `scripts/train_single_tasks.py` | Run equivalent single-task models using the frozen cohort folds. |
| `src/__init__.py` | Reproducible arterial renal CT research pipeline. |
| `src/augmentation.py` | Conservative paired 3D affine augmentation; no laterality flips. |
| `src/clinical_features.py` | Conservative covariate audit and training-only clinical transforms. |
| `src/comparison.py` | Complete OOF aggregation and paired multitask/single-task comparisons. |
| `src/config.py` | Configuration loading with portable relative paths. |
| `src/dataset.py` | Patient dataset and deterministic disk cache; augmentation is training-only. |
| `src/dicom_loader.py` | Physical-space CT/DICOM SEG loading; arrays use NIfTI x,y,z axes in RAS. |
| `src/evaluator.py` | Patient predictions and task metrics with evaluation figures. |
| `src/explainability.py` | Optional 3D input saliency, saved with spatial context and mask overlay. |
| `src/fallback_qc.py` | Conservative metadata re-read, candidate testing and raw DICOM recovery. |
| `src/inference.py` | Checkpoint restoration and inference using saved training-only feature transforms. |
| `src/inspection.py` | Complete descriptive clinical and imaging cohort report. |
| `src/logging_utils.py` | Human and machine-readable run monitoring. |
| `src/losses.py` | Training-only class weights and configurable weighted task loss. |
| `src/metrics.py` | Explicit undefined metrics, full-class OVR evaluation and paired patient bootstrap. |
| `src/models.py` | Compact 3D residual encoder with global pooling and multimodal fusion. |
| `src/patient_matching.py` | Explicit identifier matching; never use clinical row order. |
| `src/preprocessing.py` | RAS normalization, physical spacing, tumor/context crop and fixed padded input. |
| `src/qc.py` | Primary volumetric QC, cache provenance checks and cohort manifest. |
| `src/reporting.py` | Cohort and evidence report; explicitly mark experiments that have not run. |
| `src/series_finder.py` | Metadata-based arterial series discovery with phase conflict rejection. |
| `src/splits.py` | Fixed patient folds balancing marginal task labels, without rare-class removal. |
| `src/trainer.py` | Nested patient-fold training, resume, sanity checks and reproducible checkpointing. |
| `src/utils.py` | Seeds, atomic artifacts, hashes and environment provenance. |
| `src/visualization.py` | Headless CT orthogonal montages, overlays and tumor point clouds. |
| `tests/test_end_to_end.py` | Small synthetic experiment exercises training, resume, inference and paired OOF comparison. |
| `tests/test_pipeline.py` | Invariant tests for leakage, geometry, splitting, losses and checkpoint inference. |
| `train.py` | Train one fold, all outer folds, or run mandatory pretraining sanity checks. |
| `visualize.py` | Save a QC montage for one arterial CT/mask pair. |

## Frozen renal UNEST transfer-learning experiment

`renal_unest_frozen_01` is an isolated exploratory study; `renal_main_01` remains unchanged. The official MONAI renal UNEST checkpoint is pinned to a Hugging Face revision and verified against its published SHA256. The matching full model loads strictly; only its frozen `nestViT` encoder is retained for features. Third-party implementation and Apache-2.0 license are retained in `src/vendor/renal_unest/`. Local source changes only replace two absolute bundle imports with relative imports, recorded in `SOURCE.json`.

The model uses single-channel arterial CT, supplied segmentation masks, and the existing preoperative covariates. It extracts tumor, kidney-including-tumor and surrounding body-context features at fine and coarse scales (1,920 features). Fractional region occupancy pooling retains tiny tumors without interpolating class labels. Input preprocessing uses RAS, nominal 1-mm spacing, HU [-175,250], and a contextual crop fitted/padded to 96 cubed. Large crops can have lower effective resolution, recorded in the separate embedding cache metadata. Original 2-mm caches are not reused.

Only the projection, clinical fusion and classification heads train. Image feature scaling, clinical transformations and class weights fit independently to each fold's training patients. Both loss arms use the same cached features, patient folds, seed, heads and optimization settings:

- `microbatch_mean`: existing weighted cross-entropy normalization within each microbatch.
- `fixed_mean`: weighted per-patient loss normalized by the fixed expected training-population weight; final partial accumulation windows are normalized over actual patients.

The default run trains five outer folds of multitask and three single-task models per arm (40 fold runs total). It selects checkpoints by inner-validation mean macro F1, using mean unweighted validation NLL to break ties. There is no stochastic image augmentation in this frozen-feature pilot; head dropout is active during optimization. This design compares loss normalization within a frozen representation; it does not isolate pretraining from architecture/preprocessing changes against the historical CNN. Rare histologies remain data-limited and the study is exploratory after prior OOF inspection.

```bash
python -m pip install -r requirements-transfer.txt
python -m scripts.download_renal_unest
python -m scripts.train_frozen_probe --run-id renal_unest_frozen_01
# Resume after interruption; completed folds are checked and retained:
python -m scripts.train_frozen_probe --run-id renal_unest_frozen_01 --resume
```

Use a new run ID for a changed configuration. The Python download helper uses system `curl` for TLS verification and writes only to `pretrained/renal_unest/`. Checkpoint provenance and checksums must validate before extraction. The original checkpoint's published ImageVU cohort is not independently patient-auditable; this limitation remains in the load audit.

New outputs:

- `logs/renal_unest_frozen_01.log`: feature extraction and head-training progress; `logs/renal_unest_frozen_01_console.log` captures the detached process console.
- `outputs/renal_unest_frozen_process.json`: launch PID and command; its launched status is historical, not proof a process is still alive.
- `outputs/probes/renal_unest_frozen_01/status.json`: current phase, completion or exact failure.
- `outputs/probes/renal_unest_frozen_01/checkpoint_load_audit.json`: strict-load checks, revision/hash and frozen parameter count.
- `outputs/probes/renal_unest_frozen_01/qc_visualizations/`: overlays in the actual model input grid for representative cases.
- `outputs/frozen_unest_features/`: separately keyed, label-free regional embeddings and preprocessing/source metadata.
- `outputs/probes/renal_unest_frozen_01/frozen_features.npy`, `feature_patient_ids.json`, `feature_manifest.json`: audited feature matrix and patient order; `feature_progress.json` shows extraction progress.
- `outputs/probes/renal_unest_frozen_01/<loss_arm>/<model>/fold_<n>/`: splits, train-only weights/normalizers, architecture, best/last head checkpoints, metrics and predictions. Checkpoints include feature/clinical transforms and feature/split hashes; the external pretrained encoder file is needed for new-patient inference.
- `outputs/probes/renal_unest_frozen_01/<loss_arm>/comparison/`: matched multitask/single-task OOF evaluation and paired bootstrap differences.
- `outputs/probes/renal_unest_frozen_01/loss_normalization_comparison.csv`: paired fixed-minus-microbatch metric differences and intervals across loss arms.
- `outputs/probes/renal_unest_frozen_01/report.md`: completion summary and limits; generated when all stages complete.

Frozen-head checkpoints have a different model type from the historical CNN; use the dedicated inference command:

```bash
python -m scripts.infer_frozen_probe \
  --arterial /path/to/arterial.nii.gz --segmentation /path/to/mask.nii.gz \
  --clinical /path/to/preoperative.json \
  --checkpoint outputs/probes/renal_unest_frozen_01/fixed_mean/multitask/fold_0/best_model.pt \
  --output outputs/frozen_probe_prediction.json
```

| Additional Python file | Responsibility |
|---|---|
| `src/frozen_features.py` | Strict checkpoint/provenance validation, frozen encoding, regional pooling, model-grid montages and resumable embedding cache. |
| `src/frozen_probe.py` | Validated cohort loading, two loss objectives, training-only transforms, head sanity checks, resumable folds and paired comparisons. |
| `scripts/download_renal_unest.py` | Pin and download the official checkpoint/source/license; stream SHA256 verification. |
| `scripts/train_frozen_probe.py` | Launch or resume the isolated frozen-head experiment. |
| `scripts/infer_frozen_probe.py` | Restore frozen encoder/head pipeline and return new-patient probabilities using saved training transforms. |
| `tests/test_frozen_probe.py` | Check fixed-loss gradients, final accumulation windows, tiny-mask preservation, frozen encoding, fold transforms and resume. |
| `src/vendor/__init__.py` | Namespace for attributed third-party implementations. |
| `src/vendor/renal_unest/__init__.py` | Original MONAI bundle network package initializer. |
| `src/vendor/renal_unest/unest.py` | Original full UNesT segmentation architecture with two local import-path changes. |
| `src/vendor/renal_unest/unest_block.py` | Original UNesT convolution, residual and upsampling blocks. |
| `src/vendor/renal_unest/patchEmbed3D.py` | Original 3D patch embedding implementations. |
| `src/vendor/renal_unest/nest_transformer_3D.py` | Original hierarchical 3D transformer encoder. |
| `src/vendor/renal_unest/nest/__init__.py` | Original transformer utility exports. |
| `src/vendor/renal_unest/nest/utils.py` | Original attention/MLP initialization, pooling and stochastic-depth utilities. |


Saved experiment comparison (no retraining):

```bash
python -m scripts.compare_training_runs
```

This checks matching patient IDs, labels, class vocabularies and folds before paired original-CNN-minus-frozen-UNEST bootstrap comparisons. Outputs and a physician-facing interpretation are under `outputs/comparisons/main_vs_unest/`. The two experiments also differ in architecture, preprocessing, augmentation and encoder training, so this comparison does not isolate the effect of pretraining.

| Additional Python file | Responsibility |
|---|---|
| `scripts/compare_training_runs.py` | Validate matching OOF cohorts, compare the original CNN against both frozen UNEST loss arms, and save paired confidence intervals and per-class metrics. |
