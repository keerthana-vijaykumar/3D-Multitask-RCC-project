"""Conservative metadata re-read, candidate testing and raw DICOM recovery."""
from pathlib import Path
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to
from .series_finder import discover
from .dicom_loader import ImageError, load_ct, load_seg, LOAD_ERRORS


def recover(patient_id: str, directory: Path, config: dict):
    from .qc import check_pair
    # Re-read metadata instead of reusing potentially stale discovery results.
    series=discover(directory)
    arterial=[s for s in series if s["phase"]=="arterial" and s["modality"]=="CT"]
    segmentations=[s for s in series if s["phase"]=="segmentation"]
    if not arterial:
        raise ImageError("MISSING_ARTERIAL: fallback found no confirmed arterial candidate")
    if not segmentations:
        raise ImageError("MISSING_SEGMENTATION: fallback found no SEG")
    successes=[]; failures=[]
    for a in arterial:
        for s in segmentations:
            try:
                ct=load_ct(a["path"],fallback=True)
                mask=load_seg(s["path"],ct,a["path"])
                ct=nib.as_closest_canonical(ct); mask=nib.as_closest_canonical(mask)
                # Physical transforms only: never copy an affine onto a misregistered mask.
                if ct.shape!=mask.shape or not np.allclose(ct.affine,mask.affine,atol=1e-3):
                    original=float((np.asarray(mask.dataobj)>0).sum()*abs(np.linalg.det(mask.affine[:3,:3])))
                    mask=resample_from_to(mask,(ct.shape,ct.affine),order=0,cval=0)
                    after=float((np.asarray(mask.dataobj)>0).sum()*abs(np.linalg.det(mask.affine[:3,:3])))
                    if original==0 or not 0.8<=after/original<=1.2:
                        raise ImageError("GEOMETRY_MISMATCH: mask volume lost on physical resampling")
                stats=check_pair(ct,mask,config)
                successes.append((ct,mask,stats))
            except LOAD_ERRORS as exc:
                failures.append(f"{a['path']} + {s['path']}: {exc}")
    if len(successes)!=1:
        code="AMBIGUOUS_ARTERIAL_SERIES" if len(successes)>1 else "QC_FAILED_AFTER_FALLBACK"
        raise ImageError(code+": "+"; ".join(failures))
    ct,mask,stats=successes[0]
    cache=Path(config["output_dir"])/"recovered"/patient_id
    cache.mkdir(parents=True,exist_ok=True)
    ctpath,maskpath=cache/"arterial.nii.gz",cache/"segmentation.nii.gz"
    nib.save(ct,ctpath); nib.save(mask,maskpath)
    return ct,mask,str(ctpath),str(maskpath),stats
