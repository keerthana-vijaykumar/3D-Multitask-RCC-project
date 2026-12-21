"""Tumor shape, attenuation and kidney-relation features from the original CT and mask.

The CT and mask are reoriented to RAS, cropped around the tumor-bearing kidney
and resampled to isotropic 1 mm, so measurements do not depend on slice
thickness. The kidney label is read from the original mask (the updated
pipeline drops it). All features are preoperative imaging measurements.
"""
import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to, resample_to_output
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist

from .preprocessing import align_mask

DEFAULTS = {
    'spacing_mm': 1.0,
    'crop_margin_mm': 15.0,
    'tumor_label': 2,
    'kidney_label': 1,
    'low_hu_threshold': 30.0,
    'rim_mm': 3.0,
    'fat_shell_mm': 10.0,
    'fat_hu': [-190.0, -30.0],
    'entropy_bin_hu': 10.0,
    'entropy_range_hu': [-200.0, 400.0],
}

FEATURES = [
    'volume_ml', 'max_diameter_mm', 'surface_area_mm2', 'sphericity', 'elongation', 'flatness',
    'kidney_contact_mm2', 'kidney_contact_fraction', 'tumor_kidney_share',
    'hu_mean', 'hu_std', 'hu_p10', 'hu_p25', 'hu_p50', 'hu_p75', 'hu_p90', 'hu_entropy',
    'low_hu_fraction', 'largest_dark_ml', 'largest_dark_fraction', 'core_minus_rim_hu',
    'perifat_hu_mean', 'perifat_fraction',
]


def settings(config: dict | None = None) -> dict:
    """Merge user settings over the defaults."""
    return {**DEFAULTS, **(config or {})}


def resample_pair(ct: nib.Nifti1Image, mask: nib.Nifti1Image, config: dict | None = None):
    """Return (CT in HU, integer labels) on an isotropic grid around the tumor-bearing kidney."""
    cfg = settings(config)
    ct = nib.as_closest_canonical(ct)
    mask = align_mask(ct, nib.as_closest_canonical(mask))
    labels = np.rint(np.asarray(mask.dataobj)).astype(np.int16)
    tumor = labels == cfg['tumor_label']
    if not tumor.any():
        raise ValueError('EMPTY_TUMOR: tumor label absent from mask')
    organ = tumor | (labels == cfg['kidney_label'])
    components, _ = ndimage.label(organ)
    region = np.isin(components, np.unique(components[tumor]))
    points = np.argwhere(region)
    margin = np.ceil(cfg['crop_margin_mm'] / nib.affines.voxel_sizes(ct.affine)).astype(int)
    start = np.maximum(points.min(0) - margin, 0)
    stop = np.minimum(points.max(0) + 1 + margin, ct.shape)
    crop = tuple(slice(int(a), int(b)) for a, b in zip(start, stop))
    ct = nib.Nifti1Image(np.asarray(ct.dataobj, dtype=np.float32), ct.affine).slicer[crop]
    mask = nib.Nifti1Image(labels, mask.affine).slicer[crop]
    spacing = float(cfg['spacing_mm'])
    ct = resample_to_output(ct, voxel_sizes=[spacing] * 3, order=1, cval=-1024)
    mask = resample_from_to(mask, (ct.shape, ct.affine), order=0, cval=0)
    return np.asarray(ct.dataobj, dtype=np.float32), np.rint(np.asarray(mask.dataobj)).astype(np.int16)


def _face_contact(a: np.ndarray, b: np.ndarray) -> int:
    """Number of voxel faces shared between masks a and b (6-connectivity)."""
    total = 0
    for axis in range(3):
        lead = [slice(None)] * 3
        tail = [slice(None)] * 3
        lead[axis], tail[axis] = slice(1, None), slice(None, -1)
        total += int((a[tuple(lead)] & b[tuple(tail)]).sum() + (a[tuple(tail)] & b[tuple(lead)]).sum())
    return total


def _max_diameter(vertices: np.ndarray) -> float:
    try:
        vertices = vertices[ConvexHull(vertices).vertices]
    except (QhullError, ValueError):
        pass
    return float(pdist(vertices).max()) if len(vertices) > 1 else 0.0


def measure(ct: np.ndarray, labels: np.ndarray, config: dict | None = None) -> dict:
    """Compute FEATURES on an isotropic grid (spacing from config). NaN when undefined."""
    from skimage.measure import marching_cubes, mesh_surface_area
    cfg = settings(config)
    s = float(cfg['spacing_mm'])
    tumor = labels == cfg['tumor_label']
    if not tumor.any():
        raise ValueError('EMPTY_TUMOR: tumor label absent after resampling')
    voxel_mm3 = s ** 3
    volume_mm3 = float(tumor.sum()) * voxel_mm3
    out = dict.fromkeys(FEATURES, np.nan)
    out['volume_ml'] = volume_mm3 / 1000

    vertices, faces, _, _ = marching_cubes(np.pad(tumor, 1).astype(np.float32), .5, spacing=(s, s, s))
    area = float(mesh_surface_area(vertices, faces))
    out['surface_area_mm2'] = area
    out['sphericity'] = float(np.pi ** (1 / 3) * (6 * volume_mm3) ** (2 / 3) / area) if area > 0 else np.nan
    out['max_diameter_mm'] = _max_diameter(vertices)
    coords = np.argwhere(tumor) * s
    if len(coords) >= 4:
        eig = np.sort(np.linalg.eigvalsh(np.cov(coords.T)))[::-1]
        if eig[0] > 0:
            out['elongation'] = float(np.sqrt(max(eig[1], 0) / eig[0]))
            out['flatness'] = float(np.sqrt(max(eig[2], 0) / eig[0]))

    kidney = labels == cfg['kidney_label']
    components, _ = ndimage.label(tumor | kidney)
    bearing = np.isin(components, np.unique(components[tumor])) & kidney
    contact = _face_contact(tumor, bearing) * s ** 2
    out['kidney_contact_mm2'] = float(contact)
    out['kidney_contact_fraction'] = float(contact / area) if area > 0 else np.nan
    kidney_mm3 = float(bearing.sum()) * voxel_mm3
    out['tumor_kidney_share'] = volume_mm3 / (volume_mm3 + kidney_mm3)

    values = ct[tumor].astype(np.float64)
    out['hu_mean'], out['hu_std'] = float(values.mean()), float(values.std())
    for p in (10, 25, 50, 75, 90):
        out[f'hu_p{p}'] = float(np.percentile(values, p))
    low, high = cfg['entropy_range_hu']
    edges = np.arange(low, high + cfg['entropy_bin_hu'], cfg['entropy_bin_hu'])
    counts, _ = np.histogram(np.clip(values, low, high - 1e-6), bins=edges)
    prob = counts[counts > 0] / counts.sum()
    out['hu_entropy'] = float(-(prob * np.log2(prob)).sum())

    dark = tumor & (ct < cfg['low_hu_threshold'])
    out['low_hu_fraction'] = float(dark.sum() / tumor.sum())
    dark_components, n = ndimage.label(dark)
    largest = int(np.bincount(dark_components.ravel())[1:].max()) if n else 0
    out['largest_dark_ml'] = largest * voxel_mm3 / 1000
    out['largest_dark_fraction'] = largest / float(tumor.sum())

    depth = ndimage.distance_transform_edt(tumor, sampling=s)
    rim = tumor & (depth <= cfg['rim_mm'])
    core = tumor & (depth > cfg['rim_mm'])
    if core.any() and rim.any():
        out['core_minus_rim_hu'] = float(ct[core].mean() - ct[rim].mean())

    distance = ndimage.distance_transform_edt(~tumor, sampling=s)
    shell = (~tumor) & (distance <= cfg['fat_shell_mm']) & ~kidney
    fat_low, fat_high = cfg['fat_hu']
    fat = shell & (ct >= fat_low) & (ct <= fat_high)
    if shell.any():
        out['perifat_fraction'] = float(fat.sum() / shell.sum())
    if fat.sum() >= 10:
        out['perifat_hu_mean'] = float(ct[fat].mean())
    return out


def tumor_features(ct: nib.Nifti1Image, mask: nib.Nifti1Image, config: dict | None = None) -> dict:
    """Resample an original CT/mask pair to isotropic spacing and measure it."""
    image, labels = resample_pair(ct, mask, config)
    return measure(image, labels, config)


def feature_table(records, config: dict | None = None, loader=None):
    """One row of features per patient. Stops and names the patient on any failure."""
    import pandas as pd
    if loader is None:
        from .dicom_loader import load_pair as loader
    rows = []
    for row in records.itertuples(index=False):
        try:
            ct, mask = loader(str(row.arterial_path), str(row.segmentation_path))
            rows.append({'patient_id': row.patient_id, **tumor_features(ct, mask, config)})
        except Exception as exc:
            raise RuntimeError(f'Tumor feature extraction failed for patient {row.patient_id}: {exc}') from exc
    return pd.DataFrame(rows, columns=['patient_id', *FEATURES])
