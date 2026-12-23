"""Non-contrast and late-phase measurements on the arterial 1 mm grid (subtype round 05).

For each patient the arterial CT and mask are put on the same 1 mm grid as subtype round 02
(``tumor_features.resample_pair``; this module repeats its steps only to keep the grid's affine).
Each extra CT series (non-contrast or late) is loaded with the existing DICOM loader and sampled
onto that grid through DICOM patient coordinates. Breathing shift around the tumor-bearing kidney
is then corrected with a translation-only search (integer millimetres, at most ``max_shift_mm`` per
axis) that maximises mutual information between the arterial and the extra scan.

An extra scan is treated as missing when its frame of reference differs from the arterial scan,
the shift reaches the limit, it does not cover the whole tumor after alignment, or more than
``max_fat_fraction`` of the tumor-bearing kidney lands on fat (HU below ``fat_hu``) after alignment.
These checks never see a tumor-type label: ``measure_cohort`` refuses records that carry labels.

Measurements use the tumor mask shrunk by ``erode_mm`` (the full mask when fewer than
``min_eroded_voxels`` voxels remain) on both the extra and the arterial scan, and the round-02
cortex reference (``enhancement_features.cortex_mask``).
"""
import contextlib
import re
from pathlib import Path
from unittest import mock

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to, resample_to_output
from scipy import ndimage

from . import enhancement_features as enh
from .preprocessing import align_mask

DEFAULTS = {
    'spacing_mm': 1.0,
    'crop_margin_mm': 15.0,
    'tumor_label': 2,
    'kidney_label': 1,
    'cortex_depth_mm': 5.0,
    'tumor_exclusion_mm': 5.0,
    'min_cortex_voxels': 500,
    'max_shift_mm': 25,
    'registration_margin_mm': 10.0,
    'coarse_step_mm': 3,
    'mi_bins': 32,
    'mi_range_hu': [-200.0, 500.0],
    'fat_hu': -20.0,
    'max_fat_fraction': 0.05,
    'erode_mm': 2.0,
    'min_eroded_voxels': 100,
    'min_cortex_washin_hu': 20.0,
}
PHASES = ('noncontrast', 'late')
FEATURES = ['nc_tumor_hu', 'washin_tumor', 'washin_ratio', 'late_ratio', 'late_change', 'late_ratio_change']
PHASE_FEATURES = {'noncontrast': FEATURES[:3], 'late': FEATURES[3:]}
REASONS = ('different_frame_of_reference', 'shift_limit', 'tumor_not_covered', 'kidney_on_fat')
OTHER_REASONS = ('load_failed', 'unclear_phase')  # planned before any result: also counted as missing
LABEL_COLUMNS = ('subtype', 'grade', 'necrosis', 'stage', 'tumor_histologic_subtype', 'tumor_isup_grade',
                 'tumor_necrosis', 'pathology_t_stage', 'malignant')


def settings(config: dict | None = None) -> dict:
    return {**DEFAULTS, **(config or {})}


def phase_of(description: str) -> str | None:
    """'noncontrast', 'late' or None (unclear) from a series description."""
    text = description.lower()
    if re.search(r'non.?contrast|pre.?contrast|unenhanced', text):
        return 'noncontrast'
    if re.search(r'\blate\b|delay|excret|nephrograph', text):
        return 'late'
    return None


# ---------------------------------------------------------------- grids and loading

def arterial_grid(ct: nib.Nifti1Image, mask: nib.Nifti1Image, config: dict | None = None):
    """(CT, labels, affine) on the 1 mm crop grid; the same steps as ``tumor_features.resample_pair``."""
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
    return (np.asarray(ct.dataobj, dtype=np.float32), np.rint(np.asarray(mask.dataobj)).astype(np.int16),
            np.asarray(ct.affine, float))


@contextlib.contextmanager
def _any_phase():
    """Let the existing loader read a non-arterial CT series: its only phase rule is the arterial check."""
    from . import series_finder
    with mock.patch.object(series_finder, 'phase', lambda description: 'arterial'):
        yield


def load_series(directory: str) -> nib.Nifti1Image:
    """An extra CT series through ``dicom_loader.load_ct`` (all geometry checks kept)."""
    from .dicom_loader import load_ct
    with _any_phase():
        return load_ct(str(directory), True)


def frame_of_reference(directory: str) -> str:
    import pydicom
    first = next(iter(sorted(Path(directory).glob('*.dcm'))))
    return str(getattr(pydicom.dcmread(first, stop_before_pixels=True), 'FrameOfReferenceUID', ''))


def sample_on_grid(image: nib.Nifti1Image, grid_affine: np.ndarray, shape, pad: int) -> np.ndarray:
    """Values of ``image`` at the voxels of the grid padded by ``pad`` voxels per side (NaN outside it).

    A grid voxel counts as inside when it lies within half a voxel of the image's outermost voxel centres.
    """
    padded = np.asarray(shape) + 2 * pad
    shift = np.eye(4)
    shift[:3, 3] = -pad
    to_index = np.linalg.inv(image.affine) @ grid_affine @ shift
    data = np.asarray(image.dataobj, dtype=np.float32)
    out = np.empty(tuple(padded), np.float32)
    ii, jj = np.meshgrid(np.arange(padded[0]), np.arange(padded[1]), indexing='ij')
    base = np.stack([ii.ravel(), jj.ravel(), np.zeros(ii.size), np.ones(ii.size)]).astype(np.float64)
    limit = np.asarray(data.shape) - 0.5
    for k in range(padded[2]):
        base[2] = k
        index = (to_index @ base)[:3]
        inside = np.all((index >= -0.5) & (index <= limit[:, None]), axis=0)
        values = ndimage.map_coordinates(data, index, order=1, mode='nearest')
        values[~inside] = np.nan
        out[:, :, k] = values.reshape(padded[:2])
    return out


# ---------------------------------------------------------------- registration

def _bins(values: np.ndarray, cfg: dict) -> np.ndarray:
    lo, hi = cfg['mi_range_hu']
    n = cfg['mi_bins']
    out = np.clip(((np.nan_to_num(values, nan=lo) - lo) / (hi - lo) * n).astype(np.int64), 0, n - 1)
    out[np.isnan(values)] = n  # marker for "outside the scan"
    return out


def _mutual_information(fixed: np.ndarray, moving: np.ndarray, n: int) -> float:
    valid = moving < n
    if valid.sum() < 100:
        return -np.inf
    joint = np.bincount(fixed[valid] * n + moving[valid], minlength=n * n).reshape(n, n).astype(np.float64)
    joint /= joint.sum()
    pf, pm = joint.sum(1), joint.sum(0)
    nz = joint > 0
    return float((joint[nz] * np.log(joint[nz] / (pf[:, None] * pm[None, :])[nz])).sum())


def register(fixed: np.ndarray, moving_padded: np.ndarray, region: np.ndarray, pad: int,
             config: dict | None = None) -> tuple[np.ndarray, float]:
    """Integer shift (voxels = mm on the 1 mm grid) maximising mutual information inside ``region``.

    The extra scan's value for grid voxel x is taken at x + shift. Coarse search on a sub-sample of the
    region over a grid of shifts, then 1 mm hill-climbing on the full region; shifts are kept within
    +-max_shift_mm. Returns (shift, mutual information).
    """
    cfg = settings(config)
    limit = int(cfg['max_shift_mm'])
    if pad < limit + 1:
        raise ValueError('padding must exceed the shift limit')
    n = cfg['mi_bins']
    fb_all = _bins(fixed, cfg)
    mb = _bins(moving_padded, cfg).ravel()
    strides = np.array([moving_padded.shape[1] * moving_padded.shape[2], moving_padded.shape[2], 1])
    points = np.argwhere(region)
    base_all = (points + pad) @ strides
    fixed_all = fb_all[tuple(points.T)]
    coarse = (points % 2 == 0).all(1)
    base_coarse, fixed_coarse = base_all[coarse], fixed_all[coarse]

    def mi(shift, full=True):
        offset = int(np.dot(shift, strides))
        if full:
            return _mutual_information(fixed_all, mb[base_all + offset], n)
        return _mutual_information(fixed_coarse, mb[base_coarse + offset], n)

    step = int(cfg['coarse_step_mm'])
    axis = np.arange(-(limit // step) * step, limit + 1, step)
    best, best_value = np.zeros(3, int), -np.inf
    for a in axis:
        for b in axis:
            for c in axis:
                value = mi((a, b, c), full=False)
                if value > best_value:
                    best, best_value = np.array([a, b, c]), value
    starts = [best, np.zeros(3, int)]
    results = []
    neighbours = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
    for start in starts:
        current, value = start.copy(), mi(start)
        for _ in range(4 * limit):
            candidates = [current + d for d in neighbours if np.all(np.abs(current + d) <= limit)]
            values = [mi(c) for c in candidates]
            k = int(np.argmax(values))
            if values[k] <= value:
                break
            current, value = candidates[k], values[k]
        results.append((value, tuple(current)))
    value, shift = max(results)
    return np.array(shift, int), float(value)


def shifted(moving_padded: np.ndarray, shift, pad: int, shape) -> np.ndarray:
    """The extra scan on the unpadded grid after applying ``shift``."""
    s = tuple(slice(pad + int(d), pad + int(d) + int(n)) for d, n in zip(shift, shape))
    return moving_padded[s]


# ---------------------------------------------------------------- measurements

def shrunk_tumor(labels: np.ndarray, config: dict | None = None) -> tuple[np.ndarray, bool]:
    """Tumor voxels more than erode_mm inside the tumor surface; the full tumor if too few remain."""
    cfg = settings(config)
    tumor = labels == cfg['tumor_label']
    depth = ndimage.distance_transform_edt(np.pad(tumor, 1), sampling=cfg['spacing_mm'])[1:-1, 1:-1, 1:-1]
    inner = tumor & (depth > cfg['erode_mm'])
    if inner.sum() < cfg['min_eroded_voxels']:
        return tumor, False
    return inner, True


def quality(aligned: np.ndarray, labels: np.ndarray, shift, config: dict | None = None) -> dict:
    """Shift-limit, tumor-coverage and kidney-on-fat checks after alignment (no tumor-type input)."""
    cfg = settings(config)
    tumor = labels == cfg['tumor_label']
    _, kidney = enh.tumor_bearing_kidney(labels, cfg)
    kidney_values = aligned[kidney]
    covered_kidney = kidney_values[np.isfinite(kidney_values)]
    fat = float(np.mean(covered_kidney < cfg['fat_hu'])) if len(covered_kidney) else 1.0
    return {'shift_limit': bool(np.any(np.abs(np.asarray(shift)) >= cfg['max_shift_mm'])),
            'tumor_not_covered': bool(np.isnan(aligned[tumor]).any()),
            'kidney_on_fat': bool(fat > cfg['max_fat_fraction']),
            'kidney_fat_fraction': fat,
            'kidney_covered_fraction': float(len(covered_kidney) / max(1, kidney.sum()))}


def phase_values(image: np.ndarray, tumor: np.ndarray, cortex: np.ndarray | None) -> tuple[float, float]:
    """(mean tumor HU, median cortex HU) over covered voxels; NaN when undefined."""
    t = image[tumor]
    t = t[np.isfinite(t)]
    c = image[cortex] if cortex is not None else np.array([])
    c = c[np.isfinite(c)]
    return (float(t.mean()) if len(t) else np.nan, float(np.median(c)) if len(c) else np.nan)


def features(arterial: tuple[float, float], noncontrast: tuple[float, float] | None,
             late: tuple[float, float] | None, config: dict | None = None) -> dict:
    """The six round-05 features from (tumor HU, cortex HU) per phase; a missing phase gives NaN."""
    cfg = settings(config)
    a_t, a_c = arterial
    out = dict.fromkeys(FEATURES, np.nan)
    if noncontrast is not None:
        n_t, n_c = noncontrast
        out['nc_tumor_hu'] = n_t
        out['washin_tumor'] = a_t - n_t
        cortex_washin = a_c - n_c
        if np.isfinite(cortex_washin) and cortex_washin >= cfg['min_cortex_washin_hu']:
            out['washin_ratio'] = (a_t - n_t) / cortex_washin
    if late is not None:
        l_t, l_c = late
        out['late_change'] = a_t - l_t
        if np.isfinite(l_c) and l_c > 0:
            out['late_ratio'] = l_t / l_c
            if np.isfinite(a_c) and a_c > 0:
                out['late_ratio_change'] = out['late_ratio'] - a_t / a_c
    return {k: float(v) for k, v in out.items()}


def measure_series(arterial_ct: np.ndarray, labels: np.ndarray, grid_affine: np.ndarray, image: nib.Nifti1Image,
                   same_frame: bool, config: dict | None = None) -> dict:
    """Align one extra scan, run the quality checks and return its aligned volume and values."""
    cfg = settings(config)
    if not same_frame:
        return {'usable': False, 'reasons': ['different_frame_of_reference'], 'shift': None, 'aligned': None,
                'before': None}
    pad = int(cfg['max_shift_mm']) + 2
    moving = sample_on_grid(image, grid_affine, labels.shape, pad)
    tumor = labels == cfg['tumor_label']
    _, kidney = enh.tumor_bearing_kidney(labels, cfg)
    margin = cfg['registration_margin_mm'] / cfg['spacing_mm']
    region = ndimage.distance_transform_edt(~(tumor | kidney)) <= margin
    shift, mi = register(arterial_ct, moving, region, pad, cfg)
    aligned = shifted(moving, shift, pad, labels.shape)
    qc = quality(aligned, labels, shift, cfg)
    reasons = [r for r in REASONS[1:] if qc[r]]
    return {'usable': not reasons, 'reasons': reasons, 'shift': shift.tolist(), 'mutual_information': mi,
            'aligned': aligned, 'before': shifted(moving, (0, 0, 0), pad, labels.shape), **qc}


def overlay(path: Path, arterial: np.ndarray, before: np.ndarray, after: np.ndarray, labels: np.ndarray,
            title: str, config: dict | None = None) -> None:
    """Axial and coronal slices through the tumor centre: arterial, extra before and after alignment."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg = settings(config)
    tumor = labels == cfg['tumor_label']
    _, kidney = enh.tumor_bearing_kidney(labels, cfg)
    c = np.round(np.argwhere(tumor).mean(0)).astype(int)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7))
    for row, cut in enumerate([lambda v: v[:, :, c[2]].T, lambda v: v[:, c[1], :].T]):
        for col, (name, volume) in enumerate([('arterial', arterial), ('extra, before', before), ('extra, aligned', after)]):
            ax = axes[row, col]
            ax.imshow(np.nan_to_num(cut(volume), nan=-1024), cmap='gray', vmin=-160, vmax=240, origin='lower')
            ax.contour(cut(kidney.astype(float)), [0.5], colors='lime', linewidths=0.8)
            ax.contour(cut(tumor.astype(float)), [0.5], colors='red', linewidths=0.8)
            ax.set_title(f'{name} ({"axial" if row == 0 else "coronal"})', fontsize=9)
            ax.axis('off')
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=70)
    plt.close(fig)


def measure_patient(patient_id: str, arterial_path: str, segmentation_path: str, dicom_root: str,
                    config: dict | None = None, overlay_dir: str | None = None) -> tuple[dict, list[dict]]:
    """One patient's six features plus one quality row per extra series. Uses no tumor-type label."""
    from .series_finder import discover
    cfg = settings(config)
    from .dicom_loader import load_pair  # the loader subtype_02 used: NIfTI files or a DICOM folder
    ct, labels, affine = arterial_grid(*load_pair(arterial_path, segmentation_path), cfg)
    if not np.allclose(nib.affines.voxel_sizes(affine), cfg['spacing_mm']) or \
            not np.allclose(affine[:3, :3], np.eye(3) * cfg['spacing_mm']):
        raise ValueError('Arterial grid is not axis-aligned at the planned spacing')
    cortex, source = enh.cortex_mask(labels, cfg)
    cortex = None if source == enh.NO_REFERENCE else cortex
    tumor, eroded = shrunk_tumor(labels, cfg)
    arterial = phase_values(ct, tumor, cortex)
    _, kidney = enh.tumor_bearing_kidney(labels, cfg)
    arterial_fat = float(np.mean(ct[kidney] < cfg['fat_hu']))  # diagnostic only: the same fat check on the arterial scan
    series = discover(Path(dicom_root) / patient_id)
    art = [s for s in series if s['phase'] == 'arterial']
    if len(art) != 1:
        raise ValueError('AMBIGUOUS_ARTERIAL_SERIES')
    arterial_frame = frame_of_reference(art[0]['path'])
    values, rows = {'noncontrast': None, 'late': None}, []
    for s in series:
        if s['phase'] in ('arterial', 'segmentation'):
            continue
        phase = phase_of(s['description'])
        row = {'patient_id': patient_id, 'description': s['description'], 'phase': phase or 'unclear'}
        if phase is None:
            rows.append({**row, 'usable': False, 'reasons': 'unclear_phase'})
            continue
        if values[phase] is not None or any(r['phase'] == phase for r in rows):
            raise ValueError(f'More than one {phase} series')
        same = frame_of_reference(s['path']) == arterial_frame
        image = None
        if same:
            from .dicom_loader import LOAD_ERRORS
            try:
                image = load_series(s['path'])
            except LOAD_ERRORS as exc:  # planned: an unreadable extra series counts as missing
                rows.append({**row, 'usable': False, 'reasons': 'load_failed', 'error': str(exc)})
                continue
        result = measure_series(ct, labels, affine, image, same, cfg)
        if result['usable']:
            values[phase] = phase_values(result['aligned'], tumor, cortex)
        if overlay_dir and result['aligned'] is not None:
            overlay(Path(overlay_dir) / f'{patient_id}_{phase}.png', ct, result['before'], result['aligned'], labels,
                    f'{patient_id} {phase}: shift {result["shift"]} mm, '
                    f'{"usable" if result["usable"] else "missing: " + ", ".join(result["reasons"])}', cfg)
        rows.append({**row, 'usable': result['usable'], 'reasons': ';'.join(result['reasons']),
                     'shift_x': None if result['shift'] is None else result['shift'][0],
                     'shift_y': None if result['shift'] is None else result['shift'][1],
                     'shift_z': None if result['shift'] is None else result['shift'][2],
                     **{k: result.get(k) for k in ('mutual_information', 'kidney_fat_fraction', 'kidney_covered_fraction')}})
    feats = features(arterial, values['noncontrast'], values['late'], cfg)
    record = {'patient_id': patient_id, **feats, 'noncontrast_usable': values['noncontrast'] is not None,
              'late_usable': values['late'] is not None, 'tumor_mask': 'shrunk' if eroded else 'full',
              'tumor_voxels': int(tumor.sum()), 'arterial_tumor_hu': arterial[0], 'arterial_cortex_hu': arterial[1],
              'arterial_kidney_fat_fraction': arterial_fat}
    return record, rows


def _measure_one(args):
    return measure_patient(*args)


def measure_cohort(records, dicom_root: str, config: dict | None = None, overlay_dir: str | None = None,
                   workers: int = 1):
    """Feature and quality tables for all patients. Refuses records that carry any label column."""
    import pandas as pd
    present = sorted(set(records.columns) & set(LABEL_COLUMNS))
    if present:
        raise ValueError(f'Quality checks must not see labels; drop {present}')
    jobs = [(r.patient_id, str(r.arterial_path), str(r.segmentation_path), dicom_root, config, overlay_dir)
            for r in records.itertuples(index=False)]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_measure_one, jobs))
    else:
        results = [_measure_one(j) for j in jobs]
    features_table = pd.DataFrame([r[0] for r in results])
    quality_table = pd.DataFrame([row for r in results for row in r[1]])
    return features_table, quality_table
