"""Primary volumetric QC, cache provenance checks and cohort manifest."""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import pydicom
from .clinical_features import TARGETS, read_clinical, audit
from .dicom_loader import ImageError, ct_headers, load_ct, load_seg, LOAD_ERRORS
from .patient_matching import canonical_id
from .series_finder import discover
from .utils import write_json, fingerprint

LOG = logging.getLogger(__name__)

def check_pair(ct, mask, config: dict) -> dict:
    if len(ct.shape) != 3 or min(ct.shape) < 2:
        raise ImageError("CT_LOAD_FAILURE: invalid 3D dimensions")
    if ct.shape[2] < config["qc"]["min_slices"]:
        raise ImageError("INSUFFICIENT_SLICES: axial count below threshold")
    spacing = nib.affines.voxel_sizes(ct.affine)
    if not np.isfinite(spacing).all() or (spacing <= 0).any() or (spacing > 20).any():
        raise ImageError("INVALID_SPACING: spacing outside (0,20] mm")
    if not np.isfinite(ct.affine).all() or abs(np.linalg.det(ct.affine[:3,:3])) < 1e-8 or None in nib.aff2axcodes(ct.affine):
        raise ImageError("GEOMETRY_MISMATCH: invalid affine/orientation")
    if len(mask.shape)!=3 or ct.shape != mask.shape or not np.allclose(ct.affine,mask.affine,atol=1e-3):
        raise ImageError("GEOMETRY_MISMATCH: shape/spacing/origin/direction/affine differ")
    image=np.asarray(ct.dataobj,dtype=np.float32)
    seg=np.asarray(mask.dataobj)
    if not np.isfinite(image).all() or not np.isfinite(seg).all():
        raise ImageError("NONFINITE_VALUES: CT or mask NaN/Inf")
    if not np.isin(seg,config["preprocessing"]["allowed_labels"]).all():
        raise ImageError("INVALID_LABELS: labels outside configured set")
    tumor=seg == config["preprocessing"]["tumor_label"]
    if not (seg>0).any():
        raise ImageError("EMPTY_SEGMENTATION: no labeled voxels")
    if not tumor.any():
        raise ImageError("EMPTY_TUMOR: no tumor label")
    quantiles=np.percentile(image[::4,::4,::2],[0.1,50,99.9])
    if quantiles[0] < -4096 or quantiles[2] > 10000 or quantiles[2]-quantiles[0] < 100:
        raise ImageError(f"IMPLAUSIBLE_HU: percentiles={quantiles.tolist()}")
    constant=np.std(image[::8,::8,:],axis=(0,1)) < 1e-5
    if constant.any():
        raise ImageError(f"CORRUPTED_DICOM: {constant.sum()} constant slices")
    overlap=float(np.mean(image[seg>0] > -500))
    if overlap < config["qc"]["min_body_overlap"]:
        raise ImageError(f"GEOMETRY_MISMATCH: mask/body overlap {overlap:.3f}")
    ml=float(tumor.sum()*abs(np.linalg.det(ct.affine[:3,:3]))/1000)
    if not config["qc"]["min_tumor_ml"] <= ml <= config["qc"]["max_tumor_ml"]:
        raise ImageError(f"IMPLAUSIBLE_MASK_VOLUME: {ml:.4f} mL")
    return {"shape":list(ct.shape),"spacing":spacing.tolist(),"tumor_ml":ml,"body_overlap":overlap,
            "hu_quantiles":quantiles.tolist(),"orientation":list(nib.aff2axcodes(ct.affine)),
            "affine":ct.affine.tolist()}

def cached_pair(patient_id: str, arterial: dict, segmentation: dict, config: dict, fallback=False):
    cache=Path(config["nifti_root"])/("case_"+patient_id.split("-")[1])
    conversion=cache/"conversion.json"
    if not conversion.exists() or not (cache/"imaging.nii.gz").exists() or not (cache/"segmentation.nii.gz").exists():
        raise ImageError("CT_LOAD_FAILURE: converted pair or provenance missing; raw fallback required")
    provenance=json.loads(conversion.read_text())
    if provenance.get("series_uid") != arterial["uid"] or provenance.get("series_description", "").lower() != "arterial":
        raise ImageError("GEOMETRY_MISMATCH: converted CT provenance is not selected arterial UID")
    headers, affine=ct_headers(arterial["path"], fallback)
    segpath=next(Path(segmentation["path"]).glob("*.dcm"))
    segmeta=pydicom.dcmread(segpath,stop_before_pixels=True)
    source=headers[0][1]
    refs={str(s.SeriesInstanceUID) for s in getattr(segmeta,"ReferencedSeriesSequence",[])}
    if arterial["uid"] not in refs or str(source.FrameOfReferenceUID) != str(segmeta.FrameOfReferenceUID):
        raise ImageError("GEOMETRY_MISMATCH: SEG does not reference arterial frame/series")
    semantics={int(s.SegmentNumber):str(s.SegmentLabel).lower() for s in segmeta.SegmentSequence}
    if "kidney" not in semantics.get(1, "") or not any(term in semantics.get(2, "") for term in ["mass", "tumor", "lesion"]):
        raise ImageError("INVALID_LABELS: cached labels lack confirmed kidney=1, tumor=2 semantics")
    if Path(provenance.get("source_seg", "")).parent.name != Path(segmentation["path"]).name:
        raise ImageError("GEOMETRY_MISMATCH: converted mask source provenance differs")
    ct=nib.load(cache/"imaging.nii.gz"); mask=nib.load(cache/"segmentation.nii.gz")
    if ct.shape != (int(source.Columns),int(source.Rows),len(headers)) or not np.allclose(ct.affine,affine,atol=1e-3):
        raise ImageError("GEOMETRY_MISMATCH: cached CT differs from raw arterial lattice")
    return ct,mask,str(cache/"imaging.nii.gz"),str(cache/"segmentation.nii.gz")

def run_qc(config: dict, limit=None) -> pd.DataFrame:
    from .fallback_qc import recover
    from .visualization import montage
    out,logs=Path(config["output_dir"]),Path(config["log_dir"])
    out.mkdir(parents=True,exist_ok=True); logs.mkdir(parents=True,exist_ok=True)
    clinical=read_clinical(config["clinical_path"])
    clinical["patient_id"]=clinical.patient_id.map(canonical_id)
    if clinical.patient_id.duplicated().any():
        raise ValueError("Clinical patient IDs collide after canonicalization")
    audit(clinical,out/"clinical_feature_audit.csv")
    roots={}
    for p in sorted(Path(config["dicom_root"]).iterdir()):
        if not p.is_dir():
            continue
        try:
            key=canonical_id(p.name)
        except ValueError:
            LOG.warning("Unrecognized imaging directory %s",p)
            key=p.name
        if key in roots:
            raise ValueError(f"Multiple imaging directories for {key}; resolve explicitly")
        roots[key]=p
    patients=sorted(set(clinical.patient_id)|set(roots))
    if limit:
        patients=patients[:limit]
    records=[]; skips=[]; events=[]; image_stats=[]; series_inventory=[]; visualized=0
    clinical_by_id=clinical.set_index("patient_id")
    known_errors=LOAD_ERRORS
    for number,pid in enumerate(patients):
        record={"patient_id":pid,"arterial_path":"","segmentation_path":"","arterial_found":False,
                "segmentation_found":False,"qc_pass":False,"fallback_qc_used":False,
                "final_eligibility":False,"stage_label":None,"subtype_label":None,"necrosis_label":None,
                "fold":-1,"exclusion_reason":"","primary_qc_status":"not_run","fallback_qc_status":"not_run"}
        if pid in clinical_by_id.index:
            row=clinical_by_id.loc[pid]
            for short,target in zip(["stage_label","subtype_label","necrosis_label"],TARGETS):
                record[short]=row[target]
        try:
            if pid not in roots:
                raise ImageError("MISSING_IMAGING: no matched directory")
            series=discover(roots[pid]); series_inventory.extend([dict(patient_id=pid,**s) for s in series])
            arterial=[s for s in series if s["phase"]=="arterial" and s["modality"]=="CT"]
            segmentation=[s for s in series if s["phase"]=="segmentation"]
            record["arterial_found"]=bool(arterial); record["segmentation_found"]=bool(segmentation)
            if not arterial:
                raise ImageError("MISSING_ARTERIAL: no metadata-confirmed arterial CT")
            if not segmentation:
                raise ImageError("MISSING_SEGMENTATION: no SEG object")
            if len(arterial)!=1 or len(segmentation)!=1:
                raise ImageError("AMBIGUOUS_ARTERIAL_SERIES: candidate pairing needs fallback")
            record["arterial_path"]=arterial[0]["path"]; record["segmentation_path"]=segmentation[0]["path"]
            ct,mask,ctpath,maskpath=cached_pair(pid,arterial[0],segmentation[0],config)
            stats=check_pair(ct,mask,config)
            record["primary_qc_status"]="passed"
        except known_errors as exc:
            primary=str(exc)
            record["primary_qc_status"]="failed"
            record["fallback_qc_used"]=True
            try:
                if pid not in roots:
                    raise ImageError(primary)
                ct,mask,ctpath,maskpath,stats=recover(pid,roots[pid],config)
                record["fallback_qc_status"]="passed"
                events.append({"patient_id":pid,"primary_failure":primary,"fallback":"recovered"})
            except known_errors as fallback_exc:
                record["fallback_qc_status"]="failed"
                record["exclusion_reason"]=str(fallback_exc).split(":")[0]
                record["detailed_message"]=f"Primary: {primary}; fallback: {fallback_exc}"
                ct=None
        if ct is not None:
            record.update(arterial_path=ctpath,segmentation_path=maskpath,qc_pass=True)
            image_stats.append(dict(patient_id=pid,**stats))
            if visualized < config["qc"]["visualize_examples"]:
                montage(ct,mask,str(out/"qc_visualizations"/pid/"montage.png"))
                visualized+=1
            if pid not in clinical_by_id.index:
                record["exclusion_reason"]="PATIENT_ID_NOT_IN_CLINICAL_TABLE"
            elif any(record[k] is None or pd.isna(record[k]) for k in ["stage_label","subtype_label","necrosis_label"]):
                record["exclusion_reason"]="MISSING_TARGET"
                missing=[t for t,k in zip(TARGETS,["stage_label","subtype_label","necrosis_label"])
                         if record[k] is None or pd.isna(record[k])]
                record["detailed_message"]="Missing clinical targets: "+", ".join(missing)
            else:
                record["final_eligibility"]=True
        if not record["final_eligibility"]:
            skips.append({"patient_id":pid,"filepath":record["arterial_path"],"series_description":"arterial",
                          "processing_stage":"eligibility" if record["qc_pass"] else "image_qc",
                          "primary_qc_status":record["primary_qc_status"],"fallback_qc_attempted":record["fallback_qc_used"],
                          "fallback_qc_status":record["fallback_qc_status"],"skip_reason":record["exclusion_reason"],
                          "detailed_message":record.get("detailed_message",record["exclusion_reason"]),
                          "timestamp":datetime.now(timezone.utc).isoformat()})
        records.append(record)
        # Incremental logs survive interrupted QC.
        pd.DataFrame(records).to_csv(out/"dataset_manifest.partial.csv",index=False)
        LOG.info("QC %s/%s %s: %s",number+1,len(patients),pid,record["exclusion_reason"] or "passed")
    manifest=pd.DataFrame(records)
    manifest.to_csv(out/"dataset_manifest.csv",index=False)
    columns=["patient_id","filepath","series_description","processing_stage","primary_qc_status","fallback_qc_attempted","fallback_qc_status","skip_reason","detailed_message","timestamp"]
    pd.DataFrame(skips,columns=columns).to_csv(logs/"skipped_cases.csv",index=False)
    pd.DataFrame(events,columns=["patient_id","primary_failure","fallback"]).to_csv(logs/"fallback_events.csv",index=False)
    pd.DataFrame(series_inventory).to_csv(out/"series_inventory.csv",index=False)
    write_json(out/"imaging_qc_details.json",image_stats)
    counts={"total_patients":len(manifest),"passed_immediately":int((manifest.primary_qc_status=="passed").sum()),
            "passed_fallback_qc":int((manifest.fallback_qc_status=="passed").sum()),
            "image_qc_failed":int((~manifest.qc_pass).sum()),"excluded":int((~manifest.final_eligibility).sum())}
    counts.update(manifest.loc[~manifest.final_eligibility,"exclusion_reason"].value_counts().to_dict())
    pd.DataFrame(counts.items(),columns=["measure","count"]).to_csv(logs/"qc_summary.csv",index=False)
    write_json(out/"qc_provenance.json",{"config":config,"clinical_sha256":fingerprint(config["clinical_path"]),"partial":limit is not None,
               "timestamp":datetime.now(timezone.utc).isoformat(),"cache_validation":"source series UID, SEG reference/frame, source SEG name, CT lattice, volumetric QC; not a bitwise raw-to-cache pixel audit"})
    return manifest
