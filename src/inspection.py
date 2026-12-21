"""Complete descriptive clinical and imaging cohort report."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .clinical_features import read_clinical, TARGETS
from .utils import write_json

def inspect(config: dict):
    out=Path(config["output_dir"])
    data=read_clinical(config["clinical_path"])
    manifest=pd.read_csv(out/"dataset_manifest.csv",dtype={"stage_label":str,"subtype_label":str,"necrosis_label":str})
    qc=json.loads((out/"imaging_qc_details.json").read_text())
    columns={}
    for c in data:
        counts=data[c].fillna("MISSING").value_counts()
        columns[c]={"dtype":str(data[c].dtype),"missing_count":int(data[c].isna().sum()),
                    "missing_percent":float(100*data[c].isna().mean()),"counts":{str(k):int(v) for k,v in counts.items()}}
        if pd.api.types.is_numeric_dtype(data[c]):
            columns[c]["summary"]={str(k):float(v) for k,v in data[c].describe().items() if np.isfinite(v)}
    report={"total_clinical_patients":len(data),"total_imaging_patients":len([p for p in Path(config["dicom_root"]).iterdir() if p.is_dir()]),
            "matched_patients":int(manifest.patient_id.isin(data.patient_id).sum()),
            "missing_arterial":int((~manifest.arterial_found).sum()),"missing_segmentation":int((~manifest.segmentation_found).sum()),
            "failed_qc":int((~manifest.qc_pass).sum()),"modeling_patients":int(manifest.final_eligibility.sum()),
            "missing_targets":{c:int(data[c].isna().sum()) for c in TARGETS},"columns":columns,"imaging":qc,
            "exclusions":manifest.exclusion_reason.dropna().value_counts().to_dict(),
            "modeling_label_counts":{t:manifest.loc[manifest.final_eligibility,c].astype(str).value_counts().to_dict()
                                     for t,c in zip(TARGETS,["stage_label","subtype_label","necrosis_label"])},
            "warnings":["Singleton histology classes cannot appear in every fold or support reliable AUROC.",
                        "T-stage 0 retained verbatim; confirm its clinical meaning before interpreting ordinal metrics.",
                        "Complete-case targets may introduce selection bias; report necrosis missingness.",
                        "Existing converted images verified against raw metadata, not bitwise reconverted."]}
    if qc:
        imaging=pd.DataFrame([dict(patient_id=q["patient_id"],tumor_ml=q["tumor_ml"],
                    **{f"shape_{i}":q["shape"][i] for i in range(3)},
                    **{f"spacing_{i}":q["spacing"][i] for i in range(3)}) for q in qc])
        imaging.to_csv(out/"imaging_statistics.csv",index=False)
        report["imaging_distributions"]=imaging.drop(columns="patient_id").describe().to_dict()
    write_json(out/"dataset_summary.json",report)
    pd.DataFrame([{ "column":c,"dtype":v["dtype"],"missing_count":v["missing_count"],"missing_percent":v["missing_percent"]} for c,v in columns.items()]).to_csv(out/"clinical_summary.csv",index=False)
    figures=out/"figures"; figures.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(18,6))
    for ax,c in zip(axes,TARGETS):
        counts=data[c].fillna("MISSING").value_counts(); ax.bar(counts.index.astype(str),counts.values)
        ax.set_title(c); ax.tick_params(axis="x",rotation=90)
    fig.tight_layout(); fig.savefig(figures/"label_distributions.png"); plt.close(fig)
    if qc:
        fig,axes=plt.subplots(1,3,figsize=(15,4))
        for i in range(3):
            axes[0].hist(imaging[f"shape_{i}"],alpha=.4,label=f"axis {i}")
            axes[1].hist(imaging[f"spacing_{i}"],alpha=.4,label=f"axis {i}")
        axes[0].set_title("Volume dimensions (voxels)"); axes[0].legend()
        axes[1].set_title("Voxel spacing (mm)"); axes[1].legend()
        axes[2].hist(imaging.tumor_ml,bins=25); axes[2].set_title("Tumor volume (mL)")
        fig.tight_layout(); fig.savefig(figures/"imaging_distributions.png"); plt.close(fig)
    lines=["# Dataset inspection",f"Clinical table: {data.shape[0]} patients × {data.shape[1]} columns.",
           f"QC-passed: {int(manifest.qc_pass.sum())}; final complete-label cohort: {int(manifest.final_eligibility.sum())}.",
           "## Columns and missingness",pd.read_csv(out/"clinical_summary.csv").to_csv(index=False),"## Target counts"]
    for c in TARGETS:
        lines.extend([c,json.dumps(columns[c]["counts"])])
    lines.extend(["## Modeling cohort label counts",json.dumps(report["modeling_label_counts"],indent=2)])
    lines.extend(["## Limitations",*report["warnings"]])
    (out/"dataset_report.md").write_text("\n\n".join(lines))
    return report
