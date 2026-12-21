"""Predict the four outcomes for a new patient with the saved improved-stage models.

Applies the same QC as src.updated_explain.infer_updated (source-border check,
check_pair with the documented background-sentinel fallback, and the model-grid
tumor checks), then computes the same clinical, tumor and (if used) UNEST
features as training and applies each task's saved model with its transforms.
Load only trusted project model files: they are pickles.
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .dicom_loader import load_pair
from .improved_models import CLINICAL_COLUMNS, predict_members
from .preprocessing import preprocess
from .qc import check_pair
from .tumor_features import FEATURES, tumor_features
from .updated_data import CLASSES, TASKS

DEFAULT_MODELS = 'outputs/improved_01/final_models/improved_models.joblib'


def quality_checks(ct, mask, config: dict) -> None:
    """The same checks, in the same order, as the original inference path."""
    source_tumor = np.asarray(mask.dataobj) == config['preprocessing']['tumor_label']
    if source_tumor.any() and any(np.take(source_tumor, [0, source_tumor.shape[i] - 1], axis=i).any() for i in range(3)):
        raise ValueError('Tumor touches source border; review coverage before inference')
    try:
        check_pair(ct, mask, config)
    except ValueError as error:
        if not str(error).startswith('IMPLAUSIBLE_HU:'):
            raise
        from .updated_data import background_qc_view
        view, _ = background_qc_view(ct, mask)
        check_pair(view, mask, config)
    volume = preprocess(ct, mask, config['preprocessing'])
    volume[1] = (volume[1] > .75).astype(np.float32)
    if not volume[1].any():
        raise ValueError('Tumor lost during preprocessing')
    if any(np.take(volume[1], [0, volume.shape[i + 1] - 1], axis=i).any() for i in range(3)):
        raise ValueError('Tumor truncated in model grid')


def infer_improved(models_path: str, arterial: str, segmentation: str, clinical_json: str, known_subtype=None,
                   loader=load_pair, encoder=None) -> dict:
    """Run QC, build features and predict every task with the saved improved models."""
    import joblib
    bundle = joblib.load(models_path)
    config = bundle['original']
    ct, mask = loader(arterial, segmentation)
    quality_checks(ct, mask, config)
    values = json.loads(Path(clinical_json).read_text())
    row = {k: values.get(k, float('nan')) for k in CLINICAL_COLUMNS}
    row.update({f'tf_{k}': v for k, v in tumor_features(ct, mask, bundle['tumor_features']).items()})
    needs_unest = any(c.startswith('unest_') for m in bundle['models'].values() for _, cols in m['members'] for c in cols)
    if needs_unest:
        from .improved_features import pooled_features
        from .tumor_features import resample_pair
        unest = bundle['unest']
        prep = config['preprocessing']
        with tempfile.TemporaryDirectory() as temporary:
            if encoder is None:
                from .frozen_features import load_encoder
                encoder = load_encoder(config['bundle'], Path(temporary))
            image, labels = resample_pair(ct, mask, {'spacing_mm': unest.get('spacing_mm', 1.0),
                                                     'crop_margin_mm': unest.get('crop_margin_mm', 40.0),
                                                     'tumor_label': prep['tumor_label']})
            vector = pooled_features(encoder, image, labels, prep['hu_clip'], unest, prep['tumor_label'])
        row.update({f'unest_{i}': float(v) for i, v in enumerate(vector)})
    frame = pd.DataFrame([row])
    outcomes = {}
    for task in TASKS:
        model = bundle['models'][task]
        p = predict_members(model['members'], frame, task)[0]
        outcomes[task] = {'prediction': CLASSES[task][int(p.argmax())], 'probabilities': dict(zip(CLASSES[task], p.tolist())),
                          'model': model['chosen'],
                          'improved_stage_decision': bundle['decisions'].get(task, {}).get('decision')}
    subtype = known_subtype or outcomes['subtype']['prediction']
    if subtype == 'chromophobe':
        outcomes['grade'] = {'prediction': None, 'probabilities': None,
                             'applicability': 'WHO/ISUP grade not applicable to chromophobe RCC'}
    else:
        outcomes['grade']['applicability'] = 'Conditional on clear-cell or papillary RCC; not applicable to chromophobe RCC'
    return {'analysis_timepoint': 'preoperative', 'outcomes': outcomes, 'model_family': 'improved_stage',
            'tumor_features': {k: row[f'tf_{k}'] for k in FEATURES}, 'research_only': True}
