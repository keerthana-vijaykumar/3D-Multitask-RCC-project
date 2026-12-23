"""Subtype round 05 (final): do the non-contrast and late scans already in the dataset improve on subtype_02?

One planned run on the same 183 patients. Reads the finished outputs of the original run, improved_01 and
subtype_02 (never writes to them) and writes only to its own output directory.

1. The saved subtype_02 out-of-fold predictions and fold choices are reproduced exactly without the new
   features; otherwise the run stops.
2. Six extra-phase features are measured (``extra_phase_features``) without any tumor-type label.
3. In each outer fold the candidate subtype_02 chose there is taken as is; the new version adds the six
   features (mean-imputed from training patients who have that scan, fitted inside the training data, no
   missing flags) to each part that uses enhancement features, or to the clinical part when it has none.
   The new version is used in that fold only if its mean inner-CV AUROC (same inner splits as subtype_02)
   is at least ``min_auroc_gain`` higher.
4. Main result and verdict (fixed before running): clear-cell vs other AUROC, new minus subtype_02, paired
   patient bootstrap 95% CI; the new model is adopted only if the whole CI is above 0.
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import extra_phase_features as xp
from . import subtype02 as s2
from .improved_models import CLINICAL_COLUMNS, macro_auroc
from .updated_data import CLASSES, balanced_folds, clinical_transformer
from .utils import fingerprint, write_json

LOG = logging.getLogger('renal_subtype05')
NEW = list(xp.FEATURES)
ENHANCEMENT_PARTS = ('enhancement', 'clinical_tumor_enhancement')
TARGETS = s2.TARGETS
METRICS = s2.METRICS


class ReproductionError(RuntimeError):
    """The saved subtype_02 predictions could not be reproduced exactly."""


# ---------------------------------------------------------------- models

def parts_with_new(candidate: str) -> list[str]:
    """Parts of a subtype_02 candidate that receive the six features."""
    parts = s2.AVERAGES.get(candidate, (candidate,))
    chosen = [p for p in parts if p in ENHANCEMENT_PARTS]
    if chosen:
        return chosen
    if 'clinical' in parts:
        return ['clinical']
    raise ValueError(f'Candidate {candidate} has no enhancement or clinical part')


def new_numeric() -> Pipeline:
    """Mean of the training patients who have the value (NaN = no usable scan); no missing indicator."""
    return Pipeline([('impute', SimpleImputer(strategy='mean', add_indicator=False, keep_empty_features=True)),
                     ('scale', StandardScaler())])


def build_new(part: str, frame: pd.DataFrame, n_train: int, config: dict) -> tuple[Pipeline, list[str]]:
    """The subtype_02 pipeline for ``part`` with the six features added; the model step is unchanged."""
    pipeline, columns = s2.build(part, frame, n_train, config)
    if part == 'enhancement':
        prep = ColumnTransformer([('enhancement', s2._numeric(), columns), ('extra_phase', new_numeric(), NEW)])
    elif part == 'clinical_tumor_enhancement':
        extra = [c for c in columns if c not in CLINICAL_COLUMNS]
        prep = ColumnTransformer([('clinical', clinical_transformer('primary'), list(CLINICAL_COLUMNS)),
                                  ('imaging', s2._numeric(), extra), ('extra_phase', new_numeric(), NEW)])
    elif part == 'clinical':
        prep = ColumnTransformer([('clinical', clinical_transformer('primary'), list(CLINICAL_COLUMNS)),
                                  ('extra_phase', new_numeric(), NEW)])
    else:
        raise ValueError(f'The six features are not added to {part}')
    pipeline.steps[0] = ('prep', prep)
    return pipeline, columns + NEW


def fit_variant(candidate: str, new: bool, train: pd.DataFrame, y: np.ndarray, test: pd.DataFrame,
                n_classes: int, config: dict) -> np.ndarray:
    """Averaged class probabilities of the candidate (``new``: with the six features in its chosen parts)."""
    targets = parts_with_new(candidate) if new else []
    outputs = []
    for part in s2.AVERAGES.get(candidate, (candidate,)):
        pipeline, columns = (build_new if part in targets else s2.build)(part, train, len(train), config)
        pipeline.fit(train[columns], y)
        p = np.zeros((len(test), n_classes))
        p[:, pipeline.classes_] = pipeline.predict_proba(test[columns])
        outputs.append(p)
    return np.mean(outputs, axis=0)


def inner_compare(train: pd.DataFrame, y: np.ndarray, n_classes: int, config: dict, seed: int,
                  candidate: str) -> dict:
    """Mean over repeats of pooled inner-CV macro AUROC, old and new version, on subtype_02's inner splits."""
    cfg = {**s2.DEFAULTS, **config}
    splits = min(cfg['inner_folds'], int(np.bincount(y, minlength=n_classes).min()))
    if splits < 2:
        return {'old': float('nan'), 'new': float('nan')}
    scores = {'old': [], 'new': []}
    for repeat in range(cfg['inner_repeats']):
        pooled = {k: np.zeros((len(y), n_classes)) for k in scores}
        for fit_rows, held_rows in StratifiedKFold(splits, shuffle=True, random_state=seed + repeat).split(train, y):
            for k in scores:
                pooled[k][held_rows] = fit_variant(candidate, k == 'new', train.iloc[fit_rows], y[fit_rows],
                                                   train.iloc[held_rows], n_classes, config)
        for k in scores:
            scores[k].append(macro_auroc(y, pooled[k]))
    return {k: float(np.mean(v)) for k, v in scores.items()}


def nested_05(frame: pd.DataFrame, labels: np.ndarray, folds: np.ndarray, n_classes: int, config: dict, seed: int,
              chosen: dict) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """(gated probabilities, new-version-in-every-fold probabilities, per-fold log). Test labels are never read."""
    gain = {**s2.DEFAULTS, **config}['min_auroc_gain']
    gated = np.full((len(frame), n_classes), np.nan)
    always = np.full((len(frame), n_classes), np.nan)
    log = []
    for fold in sorted(np.unique(folds)):
        test, train = folds == fold, folds != fold
        candidate = chosen[int(fold)]
        scores = inner_compare(frame[train], labels[train], n_classes, config, seed + 1000 * int(fold), candidate)
        use_new = bool(np.isfinite(scores['new']) and scores['new'] - scores['old'] >= gain)
        old = fit_variant(candidate, False, frame[train], labels[train], frame[test], n_classes, config)
        new = fit_variant(candidate, True, frame[train], labels[train], frame[test], n_classes, config)
        gated[test] = new if use_new else old
        always[test] = new
        log.append({'fold': int(fold), 'candidate': candidate, 'parts_with_new': '+'.join(parts_with_new(candidate)),
                    'inner_auroc_old': scores['old'], 'inner_auroc_new': scores['new'],
                    'gain': scores['new'] - scores['old'], 'used_new': use_new})
    if not (np.isfinite(gated).all() and np.isfinite(always).all()):
        raise RuntimeError('Some patients received no out-of-fold prediction')
    return gated, always, log


# ---------------------------------------------------------------- reproduction of subtype_02

def reproduce_subtype02(frame: pd.DataFrame, saved_oof: dict, saved_selection: pd.DataFrame, models: dict,
                        seed: int) -> dict:
    """Re-run subtype_02 on the original folds without the new features; stop unless identical."""
    if list(frame.patient_id) != list(saved_oof['patient_ids']):
        raise ReproductionError('Patient order differs from the saved subtype_02 predictions')
    folds = frame.fold.to_numpy(int)
    if folds.tolist() != list(saved_oof['folds']):
        raise ReproductionError('Outer folds differ from subtype_02')
    base = frame.drop(columns=[c for c in NEW if c in frame])
    result = {}
    for target, classes in TARGETS.items():
        y = s2.target_labels(base.subtype, target)
        p, log = s2.nested_predictions(base, y, folds, len(classes), models, seed)
        saved = np.asarray(saved_oof['probabilities'][target], float)
        rows = saved_selection[saved_selection.target.eq(target)].sort_values('fold')
        chosen = {int(r['fold']): r['chosen'] for r in log}
        if not np.array_equal(p, saved):
            raise ReproductionError(f'{target}: out-of-fold probabilities differ (max |diff| '
                                    f'{np.nanmax(np.abs(p - saved)):.3g})')
        if [chosen[f] for f in sorted(chosen)] != rows.chosen.tolist():
            raise ReproductionError(f'{target}: fold choices differ from model_selection.csv')
        inner = {int(r['fold']): float(r[f'inner_auroc_{r["chosen"]}']) for r in log}
        result[target] = {'probabilities': p, 'chosen': chosen, 'inner_auroc_chosen': inner}
    return result


# ---------------------------------------------------------------- evaluation

def recall_ci(y, ours, classes, samples, seed, theirs=None) -> dict:
    """Per-class recall (or ours minus theirs) with percentile patient-bootstrap 95% CIs."""
    y = np.asarray(y)

    def recalls(idx, p):
        pred = p[idx].argmax(1)
        return np.array([np.mean(pred[y[idx] == c] == c) if (y[idx] == c).any() else np.nan
                         for c in range(len(classes))])
    every = np.arange(len(y))
    point = recalls(every, ours) - (recalls(every, theirs) if theirs is not None else 0)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        idx = rng.integers(0, len(y), len(y))
        draws.append(recalls(idx, ours) - (recalls(idx, theirs) if theirs is not None else 0))
    draws = np.array(draws)
    return {c: {'value': float(point[i]), 'lower': float(np.nanpercentile(draws[:, i], 2.5)),
                'upper': float(np.nanpercentile(draws[:, i], 97.5))} for i, c in enumerate(classes)}


def full_evaluation(y, new, old, classes, samples, seed) -> dict:
    return {'new': {**s2.evaluate(y, new, classes), 'ci': s2.value_with_ci(y, new, samples, seed),
                    'recall_ci': recall_ci(y, new, classes, samples, seed)},
            'subtype02': {**s2.evaluate(y, old, classes), 'ci': s2.value_with_ci(y, old, samples, seed),
                          'recall_ci': recall_ci(y, old, classes, samples, seed)},
            'difference': s2.paired(y, new, old, samples, seed),
            'recall_difference': recall_ci(y, new, classes, samples, seed, theirs=old)}


def availability_auroc(flags: np.ndarray, y: np.ndarray, folds: np.ndarray, n_classes: int, config: dict,
                       samples: int, seed: int) -> dict:
    """Leak check: out-of-fold model given only scan-availability flags (same C and class weights)."""
    cfg = {**s2.DEFAULTS, **config}
    strength = {'alpha': 1 / cfg['C']} if 'alpha' in LogisticRegression().get_params() else {'C': cfg['C']}
    p = np.zeros((len(y), n_classes))
    for fold in np.unique(folds):
        test = folds == fold
        model = LogisticRegression(**strength, class_weight='balanced', max_iter=5000).fit(flags[~test], y[~test])
        p[np.ix_(test, model.classes_)] = model.predict_proba(flags[test])
    return s2.value_with_ci(y, p, samples, seed)['auroc']


def shuffle_within_available(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Permute each phase's features (together) among the patients who have that usable scan."""
    out = frame.copy()
    for phase, columns in xp.PHASE_FEATURES.items():
        rows = np.flatnonzero(frame[f'{phase}_usable'].to_numpy(bool))
        out.loc[out.index[rows], columns] = frame.iloc[rng.permutation(rows)][columns].to_numpy()
    return out


# ---------------------------------------------------------------- inputs and outputs

def _median(values) -> float | None:
    values = pd.Series(values, dtype=float).dropna()
    return float(values.median()) if len(values) else None


def clean(o):
    """JSON-safe copy: NaN/inf become None, numpy scalars become Python numbers."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


def feature_provenance(records: pd.DataFrame, settings: dict, dicom_root: str) -> dict:
    source = Path(__file__).parent
    return clean({'patients': records.patient_id.tolist(), 'settings': xp.settings(settings), 'dicom_root': dicom_root,
                  'code': {n: fingerprint(source / n) for n in ('extra_phase_features.py', 'enhancement_features.py',
                                                                'tumor_features.py', 'dicom_loader.py',
                                                                'series_finder.py', 'preprocessing.py')}})


def cached_features(records, settings, dicom_root, out: Path, workers: int, measure=None):
    """Reuse the measured tables only if their provenance matches exactly (e.g. after a crash)."""
    fpath, qpath, meta = out / 'extra_phase_features.csv', out / 'extra_phase_quality.csv', out / 'extra_phase_provenance.json'
    expected = feature_provenance(records, settings, dicom_root)
    if fpath.exists() and qpath.exists() and meta.exists() and json.loads(meta.read_text()) == expected:
        return pd.read_csv(fpath), pd.read_csv(qpath), True
    measure = measure or xp.measure_cohort
    blind = records[['patient_id', 'arterial_path', 'segmentation_path']]
    features, quality = measure(blind, dicom_root, settings, str(out / 'overlays'), workers)
    features.to_csv(fpath, index=False)
    quality.to_csv(qpath, index=False)
    write_json(meta, expected)
    return features, quality, False


def subtype02_enhancement(sorted_records: pd.DataFrame, settings: dict, subtype02_dir: Path) -> pd.DataFrame:
    """outputs/subtype_02/enhancement_features.csv, read only, after its provenance check."""
    meta = json.loads((subtype02_dir / 'enhancement_provenance.json').read_text())
    if meta != s2.enhancement_provenance(sorted_records, settings):
        raise ReproductionError('subtype_02 enhancement features no longer match their scans, settings or code')
    return pd.read_csv(subtype02_dir / 'enhancement_features.csv')


def run(config: dict, original: dict, improved: dict, subtype02_config: dict, measure=None, enhancement=None,
        tumor=None, unest=None) -> dict:
    """Run round 05 end to end and write its outputs; returns the summary that the report is made from."""
    sub02_dir = Path(subtype02_config['output_dir'])
    protected = [original['output_dir'], improved['output_dir'], sub02_dir] + config.get('protected_dirs', [])
    out = s2.output_directory(config, protected)
    out.mkdir(parents=True, exist_ok=True)
    seed = config.get('seed', subtype02_config['seed'])
    samples = config.get('bootstrap_samples', 1000)
    models = {**s2.DEFAULTS, **subtype02_config.get('models', {})}
    if config.get('models') and {**s2.DEFAULTS, **config['models']} != models:
        raise ValueError('Model settings must be the same as subtype_02')
    records = s2.load_records(original)
    ids = sorted(records.patient_id)
    sorted_records = records.set_index('patient_id').loc[ids].reset_index()

    # 1. Reproduce subtype_02 exactly (no new features).
    if enhancement is None:
        enh_settings = {**subtype02_config.get('enhancement', {}), 'tumor_label': original['preprocessing']['tumor_label']}
        enhancement = subtype02_enhancement(sorted_records, enh_settings, sub02_dir)
    if tumor is None:
        tumor = s2.improved_tumor_table(records, improved, original)
    if unest is None:
        unest = s2.improved_unest_matrix(improved)
    frame = s2.model_frame(records, enhancement, tumor, unest)
    saved_oof = json.loads((sub02_dir / 'oof_predictions.json').read_text())
    saved_selection = pd.read_csv(sub02_dir / 'model_selection.csv')
    reproduced = reproduce_subtype02(frame, saved_oof, saved_selection, models, seed)
    LOG.info('SUBTYPE05 subtype_02 predictions reproduced exactly (both targets)')

    # 2. Extra-phase features, measured without labels.
    xsettings = {**config.get('extra_phase', {}), **{k: v for k, v in subtype02_config.get('enhancement', {}).items()
                                                     if k in xp.DEFAULTS},
                 'tumor_label': original['preprocessing']['tumor_label']}
    features, quality, reused = cached_features(sorted_records, xsettings, original['dicom_root'], out,
                                                int(config.get('workers', 1)), measure)
    LOG.info('SUBTYPE05 extra-phase features %s', 'reused (inputs unchanged)' if reused else 'measured')
    features = features.set_index('patient_id').loc[ids].reset_index()
    cortex_check = np.allclose(features.arterial_cortex_hu.to_numpy(float),
                               enhancement.set_index('patient_id').loc[ids, 'cortex_hu'].to_numpy(float),
                               rtol=0, atol=1e-6, equal_nan=True)
    if not cortex_check:
        raise ReproductionError('Arterial cortex HU on the round-05 grid differs from subtype_02')
    for c in NEW + ['noncontrast_usable', 'late_usable']:
        frame[c] = features[c].to_numpy()
    for c in NEW:
        frame[c] = frame[c].astype(float)

    folds = frame.fold.to_numpy(int)
    labels = frame.subtype.to_numpy(int)
    type_names = ['clear_cell', 'papillary', 'chromophobe']
    q = quality.merge(frame[['patient_id', 'subtype']], on='patient_id')
    usability = {}
    for phase in xp.PHASES:
        rows = q[q.phase.eq(phase)]
        usability[phase] = {t: {'present': int((rows.subtype == i).sum()),
                                'usable': int(((rows.subtype == i) & rows.usable.astype(bool)).sum())}
                            for i, t in enumerate(type_names)}
    reasons = {}
    for phase in xp.PHASES:
        rows = q[q.phase.eq(phase) & ~q.usable.astype(bool)]
        counts = {}
        for r in rows.reasons.fillna(''):
            for reason in str(r).split(';'):
                counts[reason] = counts.get(reason, 0) + 1
        first = rows.reasons.fillna('').map(lambda r: str(r).split(';')[0]).value_counts().to_dict()
        reasons[phase] = {'missing': int(len(rows)), 'any_reason': counts, 'first_reason': first}
    any_usable = frame.noncontrast_usable.astype(bool) | frame.late_usable.astype(bool)
    summary = {'n': len(frame), 'reproduced_subtype02': True, 'cortex_matches_subtype02': bool(cortex_check),
               'usability': usability, 'missing_reasons': reasons,
               'unclear_series': int(q.phase.eq('unclear').sum()),
               'patients_with_usable': {'noncontrast': int(frame.noncontrast_usable.astype(bool).sum()),
                                        'late': int(frame.late_usable.astype(bool).sum()),
                                        'either': int(any_usable.sum()),
                                        'both': int((frame.noncontrast_usable.astype(bool) & frame.late_usable.astype(bool)).sum())},
               'shift_mm': {phase: {'median_abs_max': float(q[q.phase.eq(phase) & q.shift_x.notna()][['shift_x', 'shift_y', 'shift_z']]
                                                        .abs().max(axis=1).median()) if q[q.phase.eq(phase) & q.shift_x.notna()].size else None}
                            for phase in xp.PHASES},
               'tumor_mask': features.tumor_mask.value_counts().to_dict(),
               'fat_diagnostic': {phase: {
                   'kidney_on_fat_scans': int(q.phase.eq(phase).mul(q.reasons.fillna('').str.contains('kidney_on_fat')).sum()),
                   'median_extra_fat_fraction_failing': _median(q.loc[q.phase.eq(phase) & q.reasons.fillna('').str.contains('kidney_on_fat'), 'kidney_fat_fraction']),
                   'median_arterial_fat_fraction_failing': _median(features.set_index('patient_id').reindex(
                       q.loc[q.phase.eq(phase) & q.reasons.fillna('').str.contains('kidney_on_fat'), 'patient_id'])
                       .get('arterial_kidney_fat_fraction', pd.Series(dtype=float))),
                   'arterial_over_limit_failing': int((features.set_index('patient_id').reindex(
                       q.loc[q.phase.eq(phase) & q.reasons.fillna('').str.contains('kidney_on_fat'), 'patient_id'])
                       .get('arterial_kidney_fat_fraction', pd.Series(dtype=float)) > xp.settings(xsettings)['max_fat_fraction']).sum())}
                   for phase in xp.PHASES},
               'feature_medians': {t: {c: float(frame.loc[labels == i, c].median()) for c in NEW}
                                   for i, t in enumerate(type_names)},
               'feature_available': {c: int(frame[c].notna().sum()) for c in NEW},
               'settings': {'models': models, 'bootstrap_samples': samples, 'seed': seed, 'extra_phase': xp.settings(xsettings),
                            'repeat_split_seeds': config['repeat_split_seeds'], 'shuffles': config['shuffles']},
               'targets': {}, 'repeats': [], 'leak': {}}

    # 3-4. Gated models on the original folds, both targets.
    oof = {}
    selection = []
    for target, classes in TARGETS.items():
        y = s2.target_labels(frame.subtype, target)
        old = reproduced[target]['probabilities']
        gated, always, log = nested_05(frame, y, folds, len(classes), models, seed, reproduced[target]['chosen'])
        for row in log:
            row['inner_old_matches_subtype02'] = bool(abs(row['inner_auroc_old'] -
                                                          reproduced[target]['inner_auroc_chosen'][row['fold']]) < 1e-12)
        selection += [{'target': target, **row} for row in log]
        sub = any_usable.to_numpy()
        entry = {'gated': full_evaluation(y, gated, old, classes, samples, seed),
                 'always_new': full_evaluation(y, always, old, classes, samples, seed),
                 'folds_used_new': [r['fold'] for r in log if r['used_new']],
                 'subgroups': {}}
        for name, mask in (('usable extra scan (either)', sub), ('usable non-contrast', frame.noncontrast_usable.to_numpy(bool)),
                           ('usable late', frame.late_usable.to_numpy(bool))):
            ys = y[mask]
            if len(np.unique(ys)) == len(classes):
                entry['subgroups'][name] = {'n': int(mask.sum()), 'class_counts': np.bincount(ys, minlength=len(classes)).tolist(),
                                            'difference': s2.paired(ys, gated[mask], old[mask], samples, seed),
                                            'always_new_difference': s2.paired(ys, always[mask], old[mask], samples, seed)}
        summary['targets'][target] = entry
        oof[target] = {'gated': gated, 'always_new': always}
        LOG.info('SUBTYPE05 %s AUROC gated %.3f vs subtype_02 %.3f', target, entry['gated']['new']['auroc'],
                 entry['gated']['subtype02']['auroc'])
    main = summary['targets']['clear_cell_vs_other']['gated']['difference']['auroc']
    summary['main'] = main
    summary['adopt'] = bool(main['lower'] is not None and main['lower'] > 0)
    pd.DataFrame(selection).to_csv(out / 'model_selection.csv', index=False)
    write_json(out / 'oof_predictions.json', clean({'patient_ids': ids, 'folds': folds.tolist(), 'targets': TARGETS,
                                                    'probabilities': {t: {k: v.tolist() for k, v in d.items()}
                                                                      for t, d in oof.items()}}))

    # Leak check 1: scan availability alone.
    y_bin = s2.target_labels(frame.subtype, 'clear_cell_vs_other')
    usable_flags = frame[['noncontrast_usable', 'late_usable']].to_numpy(float)
    present = np.column_stack([frame.patient_id.isin(q[q.phase.eq(p)].patient_id) for p in xp.PHASES]).astype(float)
    summary['leak']['availability_auroc'] = {
        'usable scans': availability_auroc(usable_flags, y_bin, folds, 2, models, samples, seed),
        'scans present in the dataset': availability_auroc(present, y_bin, folds, 2, models, samples, seed)}
    # Leak check 2: shuffle the six values among patients who have that scan.
    shuffles = []
    for i in range(int(config['shuffles'])):
        shuffled = shuffle_within_available(frame, np.random.default_rng(seed + 7000 + i))
        g, a, log = nested_05(shuffled, y_bin, folds, 2, models, seed, reproduced['clear_cell_vs_other']['chosen'])
        shuffles.append({'shuffle': i, 'gated_auroc': macro_auroc(y_bin, g), 'always_new_auroc': macro_auroc(y_bin, a),
                         'folds_used_new': sum(r['used_new'] for r in log)})
        LOG.info('SUBTYPE05 shuffle %d gated AUROC %.3f', i, shuffles[-1]['gated_auroc'])
    sh = pd.DataFrame(shuffles)
    sh.to_csv(out / 'leak_shuffles.csv', index=False)
    real = summary['targets']['clear_cell_vs_other']
    summary['leak']['shuffle'] = {
        k: {'real': real[v]['new']['auroc'], 'mean': float(sh[k].mean()), 'min': float(sh[k].min()),
            'max': float(sh[k].max()), 'at_least_real': int((sh[k] >= real[v]['new']['auroc'] - 1e-12).sum())}
        for k, v in (('gated_auroc', 'gated'), ('always_new_auroc', 'always_new'))}
    summary['leak']['shuffle']['subtype02_auroc'] = real['gated']['subtype02']['auroc']

    # Other patient splits, made the same way as the original folds (as in subtype_02).
    manifest_order = records.patient_id.tolist()
    saved_repeats = pd.read_csv(sub02_dir / 'repeated_splits.csv')
    for split_seed in config['repeat_split_seeds']:
        assignment = pd.Series(balanced_folds(records, original['training']['folds'], split_seed),
                               index=manifest_order).loc[ids].to_numpy(int)
        for target, classes in TARGETS.items():
            y = s2.target_labels(frame.subtype, target)
            base = frame.drop(columns=NEW)
            old, log02 = s2.nested_predictions(base, y, assignment, len(classes), models, seed)
            chosen = {r['fold']: r['chosen'] for r in log02}
            gated, always, log = nested_05(frame, y, assignment, len(classes), models, seed, chosen)
            saved = saved_repeats[(saved_repeats.split_seed == split_seed) & saved_repeats.target.eq(target)].auroc
            summary['repeats'].append({'split_seed': split_seed, 'target': target, 'subtype02_auroc': macro_auroc(y, old),
                                       'subtype02_matches_saved': bool(len(saved) == 1 and abs(saved.iloc[0] - macro_auroc(y, old)) < 1e-12),
                                       'gated_auroc': macro_auroc(y, gated), 'always_new_auroc': macro_auroc(y, always),
                                       'folds_used_new': sum(r['used_new'] for r in log)})
            LOG.info('SUBTYPE05 split %s %s gated %.3f vs %.3f', split_seed, target, summary['repeats'][-1]['gated_auroc'],
                     summary['repeats'][-1]['subtype02_auroc'])
    pd.DataFrame(summary['repeats']).to_csv(out / 'repeated_splits.csv', index=False)
    write_json(out / 'summary.json', clean(summary))
    (out / 'report.md').write_text(report(clean(summary)) + '\n')
    LOG.info('SUBTYPE05 report written to %s', out / 'report.md')
    return summary


# ---------------------------------------------------------------- report

_f, _table = s2._f, s2._table


def _ci(e, signed=False):
    return s2._ci(e, signed)


def report(s: dict) -> str:
    cfg = s['settings']
    x = cfg['extra_phase']
    main = s['main']
    verdict = ('ADOPT the new model: the whole 95% CI of the AUROC difference is above 0.' if s['adopt'] else
               'KEEP subtype_02 as the final model: the 95% CI of the AUROC difference is not entirely above 0.')
    blocks = ['# Subtype round 05 (final): non-contrast and late scans',
              '**Read this first.** This is the last planned round. It was designed after seeing earlier results on these '
              f'same {s["n"]} patients, and everything (features, quality rules, model rule, main result and verdict) was '
              'fixed before running it once. Because the plan was informed by earlier results on the same data, any gain '
              'needs confirming on other patients. Research use only.',
              '## Main result',
              f'Clear-cell vs other AUROC on all {s["n"]} patients: new {_f(main["ours"])} vs subtype_02 {_f(main["theirs"])}; '
              f'difference {_f(main["difference"], True)} {_ci(main, True)} (paired patient bootstrap, '
              f'{cfg["bootstrap_samples"]} resamples).',
              f'**Verdict (rule fixed in advance: adopt only if the whole CI is above 0): {verdict}**',
              f'subtype_02 reproduced exactly without the new features before anything else: '
              f'{"yes" if s["reproduced_subtype02"] else "no"}. Arterial cortex HU on this round\'s grid equals subtype_02\'s for '
              f'every patient: {"yes" if s["cortex_matches_subtype02"] else "no"}.']

    rows = []
    for phase in ('noncontrast', 'late'):
        for t, v in s['usability'][phase].items():
            rows.append([phase, t, v['present'], v['usable']])
    blocks += ['## 1. Extra scans: how many were usable',
               f'Each extra CT series was loaded with the existing DICOM loader, sampled onto the arterial {x["spacing_mm"]:g} mm '
               'grid through DICOM patient coordinates, and shifted (translation only, whole millimetres, at most '
               f'{x["max_shift_mm"]} mm per axis) to maximise mutual information around the tumor-bearing kidney '
               f'(kidney + tumor + {x["registration_margin_mm"]:g} mm). A scan counted as missing when its frame of reference '
               'differed from the arterial scan, the shift reached the limit, it did not cover the whole tumor after alignment, '
               f'or more than {x["max_fat_fraction"]:.0%} of the tumor-bearing kidney fell on fat (HU below {x["fat_hu"]:g}) '
               'after alignment. Planned in advance as well: a series the loader cannot read, or of unclear phase, counts as '
               'missing. These checks never saw tumor type.',
               _table(['phase', 'tumor type', 'scans present', 'usable'], rows)]
    for phase in ('noncontrast', 'late'):
        r = s['missing_reasons'][phase]
        blocks.append(f'{phase}: {r["missing"]} missing. First reason: '
                      + (', '.join(f'{k} {v}' for k, v in r['first_reason'].items()) or 'none')
                      + '. Any reason (a scan can fail more than one check): '
                      + (', '.join(f'{k} {v}' for k, v in r['any_reason'].items()) or 'none') + '.')
    p = s['patients_with_usable']
    blocks.append(f'Patients with a usable non-contrast scan {p["noncontrast"]}, late {p["late"]}, either {p["either"]}, '
                  f'both {p["both"]} (of {s["n"]}). Series of unclear phase: {s["unclear_series"]}. Median of the largest '
                  f'per-axis shift: non-contrast {_f(s["shift_mm"]["noncontrast"]["median_abs_max"])} mm, late '
                  f'{_f(s["shift_mm"]["late"]["median_abs_max"])} mm. Overlay images for every aligned scan are in overlays/ '
                  '(local only).')

    fd = s.get('fat_diagnostic', {})
    if fd:
        blocks.append('Diagnostic for the kidney-on-fat rule (does not change any decision): the same check run on the '
                      'arterial scan itself, for the scans that failed it. ' + ' '.join(
                          f'{phase}: {v["kidney_on_fat_scans"]} failed; median fat fraction extra scan '
                          f'{_f(v["median_extra_fat_fraction_failing"])}, arterial scan {_f(v["median_arterial_fat_fraction_failing"])}; '
                          f'arterial scan itself over the limit in {v["arterial_over_limit_failing"]}.'
                          for phase, v in fd.items()))
    blocks += ['## 2. The six features',
               f'Tumor mask shrunk by {x["erode_mm"]:g} mm (full mask when fewer than {x["min_eroded_voxels"]} voxels remain; '
               f'shrunk/full: {", ".join(f"{k} {v}" for k, v in s["tumor_mask"].items())}); the same shrunken mask on the '
               'arterial scan; cortex = the subtype_02 cortex reference (median HU). nc_tumor_hu = mean tumor HU, non-contrast; '
               'washin_tumor = arterial minus non-contrast tumor HU; washin_ratio = tumor wash-in / cortex wash-in (missing if '
               f'cortex wash-in is below {x["min_cortex_washin_hu"]:g} HU); late_ratio = late tumor HU / late cortex HU; '
               'late_change = arterial minus late tumor HU; late_ratio_change = late_ratio minus the arterial tumor/cortex ratio.',
               _table(['feature', 'patients with a value', *[f'median {t}' for t in s['feature_medians']]],
                      [[c, s['feature_available'][c], *[_f(s['feature_medians'][t][c]) for t in s['feature_medians']]]
                       for c in NEW])]

    m = cfg['models']
    blocks += ['## 3. Model rule',
               'Same outer folds, seeds, labels, C = ' f'{m["C"]}, balanced class weights and {m["inner_repeats"]} x '
               f'{m["inner_folds"]}-fold inner CV as subtype_02, for both targets. In each outer fold the candidate subtype_02 '
               'chose there is kept; the new version adds the six features to each part that uses enhancement features (to '
               'the clinical part if there is none). Missing values are filled with the mean of the training patients who have '
               'that scan, fitted inside each training fold; there are no missing flags, scan counts, names or timing among '
               f'the inputs. The new version is used in a fold only if its mean inner-CV AUROC is at least {m["min_auroc_gain"]} '
               'higher (same inner splits); otherwise the subtype_02 candidate is used unchanged.']

    titles = {'three_type': 'Three types', 'clear_cell_vs_other': 'Clear-cell vs other'}
    for target, classes in TARGETS.items():
        e = s['targets'][target]
        for variant, label in (('gated', 'final rule (new version only where inner CV chose it)'),
                               ('always_new', 'extra information: new version in every fold')):
            v = e[variant]
            blocks.append(f'### {titles[target]}: {label}')
            rows = [[metric, f'{_f(v["new"]["ci"][metric]["value"])} {_ci(v["new"]["ci"][metric])}',
                     f'{_f(v["subtype02"]["ci"][metric]["value"])} {_ci(v["subtype02"]["ci"][metric])}',
                     f'{_f(v["difference"][metric]["difference"], True)} {_ci(v["difference"][metric], True)}']
                    for metric in METRICS]
            rows += [[f'recall {c}', f'{_f(v["new"]["recall_ci"][c]["value"])} {_ci(v["new"]["recall_ci"][c])}',
                      f'{_f(v["subtype02"]["recall_ci"][c]["value"])} {_ci(v["subtype02"]["recall_ci"][c])}',
                      f'{_f(v["recall_difference"][c]["value"], True)} {_ci(v["recall_difference"][c], True)}']
                     for c in classes]
            blocks.append(_table(['metric', 'new (95% CI)', 'subtype_02 (95% CI)', 'difference (95% CI)'], rows))
            blocks.append('Confusion matrices (rows = true, columns = predicted), new | subtype_02:\n\n' + _table(
                ['true \\ predicted', *[f'new: {c}' for c in classes], *[f'subtype_02: {c}' for c in classes]],
                [[c, *v['new']['confusion_matrix'][i], *v['subtype02']['confusion_matrix'][i]] for i, c in enumerate(classes)]))
        blocks.append(f'Folds that used the new version ({titles[target].lower()}): '
                      f'{", ".join(map(str, e["folds_used_new"])) or "none"} of 0-4.')
        if e['subgroups']:
            blocks.append(f'Only patients with a usable extra scan ({titles[target].lower()}; extra information):\n\n' + _table(
                ['patients', 'n', 'AUROC final rule vs subtype_02: diff (95% CI)', 'AUROC new every fold vs subtype_02: diff (95% CI)'],
                [[name, g['n'], f'{_f(g["difference"]["auroc"]["ours"])} vs {_f(g["difference"]["auroc"]["theirs"])}: '
                                f'{_f(g["difference"]["auroc"]["difference"], True)} {_ci(g["difference"]["auroc"], True)}',
                  f'{_f(g["always_new_difference"]["auroc"]["ours"])}: {_f(g["always_new_difference"]["auroc"]["difference"], True)} '
                  f'{_ci(g["always_new_difference"]["auroc"], True)}'] for name, g in e['subgroups'].items()]))

    leak = s['leak']
    sh = leak['shuffle']
    blocks += ['## 4. Leak checks (clear-cell vs other)',
               '1. A model given only scan availability (same folds, C and class weights) should be near 0.5 if availability '
               'carries no tumor-type signal into the inputs; it is not an input of the new model in any case.',
               _table(['availability flags', 'AUROC (95% CI)'],
                      [[k, f'{_f(v["value"])} {_ci(v)}'] for k, v in leak['availability_auroc'].items()]),
               f'2. The six values shuffled among patients who have that scan, {cfg["shuffles"]} times, whole procedure rerun. '
               'If the real result is not above most shuffles, the gain is not from the measured values.',
               _table(['version', 'real AUROC', 'shuffled mean', 'shuffled range', 'shuffles >= real'],
                      [[label, _f(sh[k]['real']), _f(sh[k]['mean']), f'{_f(sh[k]["min"])} to {_f(sh[k]["max"])}',
                        f'{sh[k]["at_least_real"]}/{cfg["shuffles"]}']
                       for k, label in (('gated_auroc', 'final rule'), ('always_new_auroc', 'new in every fold'))]),
               f'subtype_02 AUROC for reference: {_f(sh["subtype02_auroc"])}.']

    blocks += ['## 5. The same procedure on 5 other patient splits (extra information)',
               'New 5-fold splits made the same way as the original folds; subtype_02 re-run on each split to get its fold '
               'choices, then the same rule.',
               _table(['split seed', 'target', 'subtype_02 AUROC', 'matches saved subtype_02', 'final rule AUROC',
                       'new every fold AUROC', 'folds using new'],
                      [[r['split_seed'], r['target'], _f(r['subtype02_auroc']), 'yes' if r['subtype02_matches_saved'] else 'no',
                        _f(r['gated_auroc']), _f(r['always_new_auroc']), r['folds_used_new']] for r in s['repeats']])]
    blocks += ['## Limitations',
               'Same patients as earlier rounds, planned after seeing their results; not an independent test. Extra scans exist '
               'for only part of the cohort, with different slice thicknesses, and patients without one get the training mean '
               '(no information). Breathing correction is translation only. Small minority classes give wide CIs. Feasibility '
               'study only.']
    return '\n\n'.join(blocks)
