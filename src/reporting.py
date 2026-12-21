"""Cohort and evidence report; explicitly mark experiments that have not run."""
import json
from pathlib import Path
import pandas as pd

def generate_report(config,comparison=None):
    out=Path(config["output_dir"])
    if comparison is None:
        candidates=sorted(out.glob("runs/*/comparison/model_comparison.csv"))
        if len(candidates)>1:
            raise ValueError("Multiple completed comparison tables found; choose one with --comparison")
        if candidates:
            comparison=candidates[0]
    if comparison is not None and not Path(comparison).is_file():
        raise FileNotFoundError(f"Comparison table not found: {comparison}")
    summary=json.loads((out/"dataset_summary.json").read_text())
    lines=["# Renal arterial CT research report",
           "Research question: can segmentation-guided multimodal multitask learning improve pathologic T-stage, histology and necrosis prediction versus equivalent single-task models?",
           f"Starting clinical N={summary['total_clinical_patients']}; imaging N={summary['total_imaging_patients']}; QC failures={summary['failed_qc']}; final complete-label N={summary['modeling_patients']}.",
           "## Exclusions",json.dumps(summary["exclusions"],indent=2),"## Labels"]
    from .clinical_features import TARGETS
    for task in TARGETS:
        lines.extend([task,json.dumps(summary["columns"][task]["counts"])])
    lines.extend(["Modeling cohort counts",json.dumps(summary.get("modeling_label_counts",{}),indent=2)])
    lines.extend(["## Architecture","Two input channels (arterial HU and kidney/tumor labels), context crop with 25 mm default margin, four compact 3D residual blocks, clinical MLP, concatenation and task heads. Group normalization supports small batches. See each run's architecture.json and config.json for exact settings.",
                  "## Validation","Fixed approximate multilabel patient folds. Outer fold held out for testing, next fold for validation/checkpoint selection, remaining folds for training. No hyperparameter selection on outer predictions. Preprocessing statistics and class weights fit only to training patients.",
                  "## Results"])
    if comparison and Path(comparison).exists():
        table=pd.read_csv(comparison)
        lines.append(f"Saved cross-validation comparison: `{comparison}`. AUROC and AUPRC below are macro one-vs-rest metrics; differences are multitask minus single-task.")
        lines.append("| Task | Metric | Single-task | Multitask | Difference | 95% difference CI | Valid bootstrap samples |\n|---|---|---:|---:|---:|---|---:|")
        result_rows=[]
        for row in table.itertuples(index=False):
            result_rows.append(f"| {row.task} | {row.metric} | {row.single_task:.4f} | {row.multitask:.4f} | {row.difference:+.4f} | [{row.ci_lower:+.4f}, {row.ci_upper:+.4f}] | {row.valid_bootstraps} |")
        lines[-1]+="\n"+"\n".join(result_rows)
        lines.append("### Interpretation")
        for row in table.loc[table.metric=="auroc"].itertuples(index=False):
            if row.ci_lower<=0<=row.ci_upper:
                conclusion="The interval includes zero; an AUROC advantage is not established."
            elif row.ci_upper<0:
                conclusion="The saved interval is below zero, favoring single-task AUROC in this exploratory comparison."
            else:
                conclusion="The saved interval is above zero, favoring multitask AUROC in this exploratory comparison; independent confirmation is required."
            lines.append(f"{row.task}: {conclusion} Valid AUROC bootstrap samples: {row.valid_bootstraps}.")
        audit_path=out/"audit"/"output_audit.json"
        if audit_path.exists():
            audit=json.loads(audit_path.read_text())
            if Path(audit["run_directory"]).resolve()==Path(comparison).parent.parent.resolve():
                lines.append(f"Output integrity audit: {audit['completed_fold_runs']}/{audit['expected_fold_runs']} fold runs verified; {audit['unique_oof_patients_per_model']} unique out-of-fold patients per model. See `audit/output_audit.json` for checks and limits.")
                counts=audit.get("prediction_counts",{}).get("tumor_histologic_subtype/tumor_histologic_subtype",{})
                if len(counts)==1:
                    label,count=next(iter(counts.items()))
                    lines.append(f"Histology warning: the single-task classifier predicts {label} for all {count} out-of-fold patients. Its accuracy reflects majority-class prediction, not effective discrimination across subtypes. Review per-class recall and macro F1 before interpreting accuracy. Use validation-only model development and retain these results as the original experiment.")
        lines.append("See comparison directories for OOF predictions, confusion matrices, ROC/PR and calibration figures. Interpret paired bootstrap intervals and their valid replicate counts; do not infer benefit from point estimates alone.")
        lines.append("Bootstrap intervals resample patients while holding fitted models fixed; they do not capture all training variability. Rare-class AUROC/AUPRC intervals omit samples lacking an original class and may retain few samples. Multiple endpoints are exploratory and have no multiplicity correction.")
    else:
        lines.append("Full cross-validation and model comparison have not been completed. No predictive performance or multitask superiority is established.")
    lines.extend(["## Ablations","Supported: multimodal, imaging_only, clinical_only, ct_only (same segmentation-defined crop; removes mask channel only), tumor_roi (zeros outside tumor within the same crop). Run each in an isolated output directory. ct_only does not remove the segmentation dependency of localization. No ablation results are claimed until experiments finish.",
                  "## Limitations","Small cohort, severe class imbalance and singleton histologies, internal validation only, CT acquisition heterogeneity, conversion provenance limitations, complete-case selection for missing necrosis, and substantial overfitting risk. Masks must be available at preoperative inference. Segmentation provenance and preoperative availability require expert confirmation. Stage 0 retained as recorded and is not assumed to be an ordinal pathologic category. Age at nephrectomy is a proxy for age at inference. External validation is required; these models are research software and do not establish clinical utility."])
    path=out/"research_report.md"; path.write_text("\n\n".join(lines)); return path
