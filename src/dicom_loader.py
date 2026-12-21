"""Physical-space CT/DICOM SEG loading; arrays use NIfTI x,y,z axes in RAS."""
from pathlib import Path
import numpy as np
import nibabel as nib
import pydicom
import zlib

LOAD_ERRORS = (OSError, ValueError, AttributeError, KeyError, IndexError, RuntimeError,
               StopIteration, EOFError, pydicom.errors.InvalidDicomError,
               nib.filebasedimages.ImageFileError, zlib.error)

class ImageError(ValueError):
    """Patient-specific load or geometry failure."""

LPS_TO_RAS = np.diag([-1., -1., 1., 1.])

def ct_headers(directory: str, fallback: bool = False):
    entries = [(p, pydicom.dcmread(p, stop_before_pixels=True)) for p in sorted(Path(directory).glob("*.dcm"))]
    if not entries:
        raise ImageError("CT_LOAD_FAILURE: no DICOM slices")
    if any(str(d.Modality) != "CT" for _, d in entries):
        raise ImageError("CORRUPTED_DICOM: non-CT object in arterial directory")
    from .series_finder import phase
    if any(phase(str(getattr(d, "SeriesDescription", ""))) != "arterial" for _, d in entries):
        raise ImageError("MISSING_ARTERIAL: CT metadata does not unambiguously identify arterial phase")
    if len({str(d.SeriesInstanceUID) for _, d in entries}) != 1:
        raise ImageError("AMBIGUOUS_ARTERIAL_SERIES: mixed SeriesInstanceUID")
    first = entries[0][1]
    orientation = np.asarray(first.ImageOrientationPatient, dtype=float)
    a, b = orientation[:3], orientation[3:]
    normal = np.cross(a, b)
    if not np.allclose([np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(normal)], 1, atol=1e-4):
        raise ImageError("GEOMETRY_MISMATCH: invalid DICOM orientation")
    if any(not np.allclose(d.ImageOrientationPatient, orientation, atol=1e-4) or
           not np.allclose(d.PixelSpacing, first.PixelSpacing, atol=1e-4) or
           (d.Rows, d.Columns) != (first.Rows, first.Columns) for _, d in entries):
        raise ImageError("CORRUPTED_DICOM: inconsistent slice geometry")
    entries.sort(key=lambda item: float(np.dot(item[1].ImagePositionPatient, normal)))
    clean = []
    for item in entries:
        if clean and abs(np.dot(np.asarray(item[1].ImagePositionPatient) - np.asarray(clean[-1][1].ImagePositionPatient), normal)) < 1e-4:
            if not fallback:
                raise ImageError("CORRUPTED_DICOM: duplicate positions; fallback required")
            if str(item[1].SOPInstanceUID) != str(clean[-1][1].SOPInstanceUID):
                raise ImageError("CORRUPTED_DICOM: conflicting slices at same position")
            continue
        clean.append(item)
    if len(clean) < 8:
        raise ImageError("INSUFFICIENT_SLICES: fewer than eight unique slices")
    positions = np.array([d.ImagePositionPatient for _, d in clean], float)
    steps = np.diff(positions, axis=0)
    step = np.median(steps, axis=0)
    if not np.allclose(steps, step, atol=0.02):
        raise ImageError("CORRUPTED_DICOM: irregular slice intervals or missing slices")
    affine = np.eye(4)
    affine[:3, 0] = a * float(first.PixelSpacing[1])
    affine[:3, 1] = b * float(first.PixelSpacing[0])
    affine[:3, 2] = step
    affine[:3, 3] = positions[0]
    return clean, LPS_TO_RAS @ affine

def load_ct(directory: str, fallback: bool = False) -> nib.Nifti1Image:
    headers, affine = ct_headers(directory, fallback)
    array = np.stack([pydicom.dcmread(p).pixel_array.T.astype(np.float32) * float(getattr(d, "RescaleSlope", 1))
                      + float(getattr(d, "RescaleIntercept", 0)) for p, d in headers], axis=2)
    return nib.Nifti1Image(array, affine)

def load_seg(directory: str, ct: nib.Nifti1Image, arterial: str) -> nib.Nifti1Image:
    paths = list(Path(directory).glob("*.dcm"))
    if len(paths) != 1:
        raise ImageError("SEGMENTATION_LOAD_FAILURE: expected one DICOM SEG object")
    seg = pydicom.dcmread(paths[0])
    headers, _ = ct_headers(arterial, True)
    source = headers[0][1]
    if str(seg.FrameOfReferenceUID) != str(source.FrameOfReferenceUID):
        raise ImageError("GEOMETRY_MISMATCH: SEG and CT FrameOfReferenceUID differ")
    references = {str(r.SeriesInstanceUID) for r in getattr(seg, "ReferencedSeriesSequence", [])}
    if str(source.SeriesInstanceUID) not in references:
        raise ImageError("GEOMETRY_MISMATCH: SEG does not reference arterial series")
    labels = {int(s.SegmentNumber): str(s.SegmentLabel).lower() for s in seg.SegmentSequence}
    mapping = {n: 2 if any(t in name for t in ["tumor", "mass", "lesion"]) else 1 if "kidney" in name else -1 for n, name in labels.items()}
    if -1 in mapping.values():
        raise ImageError("INVALID_LABELS: unknown SEG segment semantics")
    shared = seg.SharedFunctionalGroupsSequence[0]
    iop = np.array(shared.PlaneOrientationSequence[0].ImageOrientationPatient, float)
    spacing = shared.PixelMeasuresSequence[0].PixelSpacing
    inv = np.linalg.inv(ct.affine)
    expected = LPS_TO_RAS[:3, :3] @ np.column_stack([iop[:3]*float(spacing[1]), iop[3:]*float(spacing[0])])
    if not np.allclose(expected, ct.affine[:3, :2], atol=1e-3):
        raise ImageError("GEOMETRY_MISMATCH: SEG in-plane geometry differs")
    out = np.zeros(ct.shape, np.uint8)
    pixels = seg.pixel_array
    for frame, plane in zip(seg.PerFrameFunctionalGroupsSequence, pixels):
        point = LPS_TO_RAS @ np.r_[np.array(frame.PlanePositionSequence[0].ImagePositionPatient, float), 1]
        index = (inv @ point)[:3]
        if not np.allclose(index, np.round(index), atol=0.05) or not np.allclose(index[:2], 0, atol=0.05):
            raise ImageError("GEOMETRY_MISMATCH: SEG frame off CT lattice")
        z = int(round(index[2]))
        if z < 0 or z >= ct.shape[2] or plane.T.shape != ct.shape[:2]:
            raise ImageError("GEOMETRY_MISMATCH: SEG frame outside CT")
        label = mapping[int(frame.SegmentIdentificationSequence[0].ReferencedSegmentNumber)]
        out[:, :, z] = np.maximum(out[:, :, z], plane.T.astype(np.uint8)*label)
    return nib.Nifti1Image(out, ct.affine)

def load_pair(arterial: str, segmentation: str):
    if Path(arterial).is_dir():
        ct = load_ct(arterial, True)
        mask = load_seg(segmentation, ct, arterial) if Path(segmentation).is_dir() else nib.load(segmentation)
    else:
        ct, mask = nib.load(arterial), nib.load(segmentation)
    return ct, mask
