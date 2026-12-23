"""Tumor enhancement relative to the patient's own normal kidney cortex (subtype round 02).

The original CT and mask are put on the same isotropic 1 mm grid as the improved
stage (``tumor_features.resample_pair``). Normal cortex is taken from the
tumor-bearing kidney: kidney voxels within ``cortex_depth_mm`` of the kidney's
outer surface and more than ``tumor_exclusion_mm`` from the tumor. The outer
surface is the boundary of the kidney + tumor organ with enclosed holes filled,
so the tumor-kidney interface is not counted as surface. If fewer than
``min_cortex_voxels`` such voxels exist, all kidney voxels more than
``tumor_exclusion_mm`` from the tumor are used instead, and that is recorded.
The cortex reference is the median HU of the chosen voxels.
"""
import numpy as np
from scipy import ndimage

from .tumor_features import resample_pair

DEFAULTS = {
    'spacing_mm': 1.0,
    'crop_margin_mm': 15.0,
    'tumor_label': 2,
    'kidney_label': 1,
    'cortex_depth_mm': 5.0,
    'tumor_exclusion_mm': 5.0,
    'min_cortex_voxels': 500,
    'nondark_hu': 30.0,
    'top_fraction': 0.10,
}

FEATURES = [
    'enh_mean_ratio',      # tumor mean HU / cortex HU
    'enh_p90_ratio',       # tumor 90th-percentile HU / cortex HU
    'enh_mean_diff',       # tumor mean HU - cortex HU
    'enh_p90_diff',        # tumor 90th-percentile HU - cortex HU
    'enh_top10_ratio',     # mean of the brightest 10% of tumor voxels / cortex HU
    'enh_nondark_ratio',   # mean of tumor voxels with HU >= nondark_hu / cortex HU
    'enh_std_ratio',       # tumor HU standard deviation / cortex HU
    'cortex_hu',           # median HU of the cortex reference
]
RECORD = ['cortex_source', 'cortex_voxels', 'tumor_voxels', 'nondark_voxels']
CORTEX = 'cortex'
FALLBACK = 'all_kidney_away_from_tumor'
NO_REFERENCE = 'none'


def settings(config: dict | None = None) -> dict:
    return {**DEFAULTS, **(config or {})}


def tumor_bearing_kidney(labels: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """(tumor, kidney voxels connected to the tumor) masks."""
    tumor = labels == cfg['tumor_label']
    kidney = labels == cfg['kidney_label']
    components, _ = ndimage.label(tumor | kidney)
    bearing = np.isin(components, np.unique(components[tumor])) & kidney
    return tumor, bearing


def cortex_mask(labels: np.ndarray, config: dict | None = None) -> tuple[np.ndarray, str]:
    """Cortex reference voxels and which rule produced them (CORTEX, FALLBACK or NO_REFERENCE)."""
    cfg = settings(config)
    s = float(cfg['spacing_mm'])
    tumor, kidney = tumor_bearing_kidney(labels, cfg)
    if not tumor.any():
        raise ValueError('EMPTY_TUMOR: tumor label absent')
    organ = ndimage.binary_fill_holes(np.pad(tumor | kidney, 1))[1:-1, 1:-1, 1:-1]
    # Depth below the outer surface: distance to the nearest voxel outside the organ (padding = outside).
    depth = ndimage.distance_transform_edt(np.pad(organ, 1), sampling=s)[1:-1, 1:-1, 1:-1]
    from_tumor = ndimage.distance_transform_edt(~tumor, sampling=s)
    away = kidney & (from_tumor > cfg['tumor_exclusion_mm'])
    cortex = away & (depth <= cfg['cortex_depth_mm'])
    if cortex.sum() >= cfg['min_cortex_voxels']:
        return cortex, CORTEX
    if away.any():
        return away, FALLBACK
    return away, NO_REFERENCE


def measure(ct: np.ndarray, labels: np.ndarray, config: dict | None = None) -> dict:
    """FEATURES plus RECORD on an isotropic grid. Ratios are NaN when the cortex HU is not positive."""
    cfg = settings(config)
    tumor = labels == cfg['tumor_label']
    if not tumor.any():
        raise ValueError('EMPTY_TUMOR: tumor label absent')
    reference, source = cortex_mask(labels, cfg)
    values = np.sort(ct[tumor].astype(np.float64))
    top_n = max(1, int(np.ceil(cfg['top_fraction'] * len(values))))
    nondark = values[values >= cfg['nondark_hu']]
    stats = {'mean': values.mean(), 'p90': np.percentile(values, 90), 'top': values[-top_n:].mean(),
             'nondark': nondark.mean() if len(nondark) else np.nan, 'std': values.std()}
    out = dict.fromkeys(FEATURES, np.nan)
    out.update(cortex_source=source, cortex_voxels=int(reference.sum()), tumor_voxels=int(tumor.sum()),
               nondark_voxels=int(len(nondark)))
    if source == NO_REFERENCE:
        return out
    cortex = float(np.median(ct[reference]))
    out['cortex_hu'] = cortex
    out['enh_mean_diff'] = float(stats['mean'] - cortex)
    out['enh_p90_diff'] = float(stats['p90'] - cortex)
    if cortex > 0:
        out['enh_mean_ratio'] = float(stats['mean'] / cortex)
        out['enh_p90_ratio'] = float(stats['p90'] / cortex)
        out['enh_top10_ratio'] = float(stats['top'] / cortex)
        out['enh_nondark_ratio'] = float(stats['nondark'] / cortex)
        out['enh_std_ratio'] = float(stats['std'] / cortex)
    return out


def enhancement_features(ct, mask, config: dict | None = None) -> dict:
    """Resample an original CT/mask pair to the 1 mm grid and measure it."""
    cfg = settings(config)
    image, labels = resample_pair(ct, mask, {k: cfg[k] for k in ('spacing_mm', 'crop_margin_mm', 'tumor_label',
                                                                  'kidney_label')})
    return measure(image, labels, cfg)


def feature_table(records, config: dict | None = None, loader=None):
    """One row per patient. Stops and names the patient on any failure."""
    import pandas as pd
    if loader is None:
        from .dicom_loader import load_pair as loader
    rows = []
    for row in records.itertuples(index=False):
        try:
            ct, mask = loader(str(row.arterial_path), str(row.segmentation_path))
            rows.append({'patient_id': row.patient_id, **enhancement_features(ct, mask, config)})
        except Exception as exc:
            raise RuntimeError(f'Enhancement feature extraction failed for patient {row.patient_id}: {exc}') from exc
    return pd.DataFrame(rows, columns=['patient_id', *FEATURES, *RECORD])
