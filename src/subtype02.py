"""Subtype round 02: enhancement features and nested subtype models on the same 183 patients.

One pre-planned round. Reads the finished original runs and outputs/improved_01
(never writes to them) and writes only to its own output directory.

Targets: the three subtypes, and clear-cell vs other (papillary + chromophobe).
Candidates: (a) clinical, (b) enhancement only, (c) clinical + tumor + enhancement,
(d) average of b and UNEST, (e) average of b, c and UNEST. Per target and outer
fold, a candidate is chosen by repeated stratified inner CV on outer-training
patients only (clinical is the reference; another candidate must gain at least
``min_auroc_gain`` mean inner AUROC), refit on all outer-training patients and
scored once on the outer-test fold. Predictions use argmax; no thresholds are tuned.
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import enhancement_features as enh
from .improved_models import CLINICAL_COLUMNS, check_inputs, choose, macro_auroc
from .metrics import bootstrap, classification_metrics
from .updated_data import CLASSES, balanced_folds, clinical_transformer
from .utils import fingerprint, write_json

LOG = logging.getLogger('renal_subtype02')

TARGETS = {'three_type': CLASSES['subtype'], 'clear_cell_vs_other': ['clear_cell_rcc', 'other']}
BASES = ('clinical', 'enhancement', 'clinical_tumor_enhancement', 'unest_pca')
AVERAGES = {'avg_enhancement_unest': ('enhancement', 'unest_pca'),
            'avg_enhancement_cte_unest': ('enhancement', 'clinical_tumor_enhancement', 'unest_pca')}
CANDIDATES = ['clinical', 'enhancement', 'clinical_tumor_enhancement', *AVERAGES]
NAMES = {'clinical': '(a) clinical', 'enhancement': '(b) enhancement only',
         'clinical_tumor_enhancement': '(c) clinical + tumor + enhancement',
         'avg_enhancement_unest': '(d) average of b and UNEST',
         'avg_enhancement_cte_unest': '(e) average of b, c and UNEST'}
DEFAULTS = {'C': 0.1, 'pca_components': 20, 'inner_folds': 5, 'inner_repeats': 3, 'min_auroc_gain': 0.02}
METRICS = ['auroc', 'macro_f1', 'balanced_accuracy']
ORIGINALS = ['resnet18', 'unest_frozen', 'clinical_only']
MAIN_REFERENCES = ['unest_frozen', 'improved_01']


# ---------------------------------------------------------------- labels and scores

def target_labels(subtype: np.ndarray, target: str) -> np.ndarray:
    """Three-type labels as stored, or 0 = clear-cell / 1 = papillary or chromophobe."""
    subtype = np.asarray(subtype, int)
    if (subtype < 0).any():
        raise ValueError('Every patient in this cohort must have a subtype label')
    if target == 'three_type':
        return subtype
    if target == 'clear_cell_vs_other':
        return (subtype > 0).astype(int)
    raise ValueError(f'Unknown target: {target}')


def collapse(probabilities: np.ndarray) -> np.ndarray:
    """Clear-cell vs other probabilities from three-type ones: [P(cc), P(papillary) + P(chromophobe)]."""
    p = np.asarray(probabilities, float)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError('Expected three-type probabilities')
    return np.stack([p[:, 0], p[:, 1] + p[:, 2]], axis=1)


def scores_for(probabilities: np.ndarray, target: str) -> np.ndarray:
    return probabilities if target == 'three_type' else collapse(probabilities)


# ---------------------------------------------------------------- models

def enhancement_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith('enh_') or c == 'cortex_hu']


def tumor_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith('tf_')]


def unest_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith('unest_')]


def _numeric() -> Pipeline:
    return Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)), ('scale', StandardScaler())])


def build(name: str, frame: pd.DataFrame, n_train: int, config: dict) -> tuple[Pipeline, list[str]]:
    """Unfitted pipeline and its input columns; every transform is fit inside the pipeline."""
    cfg = {**DEFAULTS, **config}
    if name == 'clinical':
        columns, prep = list(CLINICAL_COLUMNS), clinical_transformer('primary')
    elif name == 'enhancement':
        columns, prep = enhancement_columns(frame), _numeric()
    elif name == 'clinical_tumor_enhancement':
        extra = tumor_columns(frame) + enhancement_columns(frame)
        columns = list(CLINICAL_COLUMNS) + extra
        prep = ColumnTransformer([('clinical', clinical_transformer('primary'), list(CLINICAL_COLUMNS)),
                                  ('imaging', _numeric(), extra)])
    elif name == 'unest_pca':
        columns = unest_columns(frame)
        components = max(1, min(cfg['pca_components'], n_train - 1, len(columns)))
        prep = Pipeline([('scale', StandardScaler()), ('pca', PCA(n_components=components, whiten=True, random_state=0))])
    else:
        raise ValueError(f'Unknown base model: {name}')
    if not columns:
        raise ValueError(f'No input columns for {name}')
    check_inputs(columns)
    # scikit-learn 1.10 replaced C with alpha = 1/C; same rule as src/improved_models.py.
    strength = {'alpha': 1 / cfg['C']} if 'alpha' in LogisticRegression().get_params() else {'C': cfg['C']}
    return Pipeline([('prep', prep), ('model', LogisticRegression(**strength, class_weight='balanced',
                                                                  max_iter=5000))]), columns


def fit_predict(name: str, train: pd.DataFrame, y: np.ndarray, test: pd.DataFrame, n_classes: int,
                config: dict) -> np.ndarray:
    """Fit a base or averaged candidate on train only; averaged class probabilities for test."""
    outputs = []
    for part in AVERAGES.get(name, (name,)):
        pipeline, columns = build(part, train, len(train), config)
        pipeline.fit(train[columns], y)
        p = np.zeros((len(test), n_classes))
        p[:, pipeline.classes_] = pipeline.predict_proba(test[columns])
        outputs.append(p)
    return np.mean(outputs, axis=0)


def inner_scores(train: pd.DataFrame, y: np.ndarray, n_classes: int, config: dict, seed: int,
                 names=CANDIDATES) -> dict:
    """Mean over repeats of pooled inner-CV macro AUROC per candidate (outer-training rows only)."""
    cfg = {**DEFAULTS, **config}
    smallest = int(np.bincount(y, minlength=n_classes).min())
    splits = min(cfg['inner_folds'], smallest)
    if splits < 2:
        return {name: float('nan') for name in names}
    bases = sorted({p for n in names for p in AVERAGES.get(n, (n,))})
    results = {name: [] for name in names}
    for repeat in range(cfg['inner_repeats']):
        pooled = {b: np.zeros((len(y), n_classes)) for b in bases}
        for fit_rows, held_rows in StratifiedKFold(splits, shuffle=True, random_state=seed + repeat).split(train, y):
            for b in bases:
                pooled[b][held_rows] = fit_predict(b, train.iloc[fit_rows], y[fit_rows], train.iloc[held_rows],
                                                   n_classes, config)
        for name in names:
            p = np.mean([pooled[b] for b in AVERAGES[name]], axis=0) if name in AVERAGES else pooled[name]
            results[name].append(macro_auroc(y, p))
    return {name: float(np.mean(v)) for name, v in results.items()}


def nested_predictions(frame: pd.DataFrame, labels: np.ndarray, folds: np.ndarray, n_classes: int, config: dict,
                       seed: int) -> tuple[np.ndarray, list[dict]]:
    """Out-of-fold probabilities over the given outer folds, plus the per-fold selection log.

    Outer-test labels are never read: inner CV, selection and fitting use outer-training rows only.
    """
    gain = {**DEFAULTS, **config}['min_auroc_gain']
    probabilities = np.full((len(frame), n_classes), np.nan)
    log = []
    for fold in sorted(np.unique(folds)):
        test = folds == fold
        train = ~test
        scores = inner_scores(frame[train], labels[train], n_classes, config, seed + 1000 * int(fold))
        chosen = choose(scores, gain)
        probabilities[test] = fit_predict(chosen, frame[train], labels[train], frame[test], n_classes, config)
        log.append({'fold': int(fold), 'chosen': chosen, 'train_n': int(train.sum()),
                    **{f'inner_auroc_{k}': v for k, v in scores.items()}})
    if not np.isfinite(probabilities).all():
        raise RuntimeError('Some patients received no out-of-fold prediction')
    return probabilities, log


# ---------------------------------------------------------------- evaluation

def evaluate(y: np.ndarray, probabilities: np.ndarray, classes: list[str]) -> dict:
    m = classification_metrics(y, probabilities, classes)
    return {'auroc': m['auroc'], 'macro_f1': m['macro_f1'], 'balanced_accuracy': m['balanced_accuracy'],
            'recall': {c: m['per_class'][c]['recall'] for c in classes}, 'confusion_matrix': m['confusion_matrix']}


def value_with_ci(y, probabilities, samples: int, seed: int) -> dict:
    """Metric values with percentile patient-bootstrap 95% CIs."""
    point = scalar(y, probabilities)
    ci = bootstrap(y, probabilities, samples=samples, seed=seed) if samples else {}
    return {m: {'value': point[m], 'lower': ci.get(m, {}).get('lower'), 'upper': ci.get(m, {}).get('upper')}
            for m in METRICS}


def scalar(y, probabilities) -> dict:
    from .metrics import scalar_metrics
    return scalar_metrics(np.asarray(y), np.asarray(probabilities))


def paired(y, ours, theirs, samples: int, seed: int) -> dict:
    """Ours minus theirs per metric with paired patient-bootstrap 95% CIs (models fixed)."""
    a, b = scalar(y, ours), scalar(y, theirs)
    ci = bootstrap(y, ours, theirs, samples=samples, seed=seed) if samples else {}
    return {m: {'ours': a[m], 'theirs': b[m], 'difference': a[m] - b[m],
                'lower': ci.get(m, {}).get('lower'), 'upper': ci.get(m, {}).get('upper'),
                'valid_bootstraps': ci.get(m, {}).get('valid_replicates')} for m in METRICS}


# ---------------------------------------------------------------- inputs

def output_directory(config: dict, protected: list) -> Path:
    out = Path(config['output_dir']).resolve()
    for other in protected:
        other = Path(other).resolve()
        if out == other or other in out.parents or out in other.parents:
            raise ValueError(f'output_dir {out} must be separate from {other}')
    return out


def load_records(original: dict) -> pd.DataFrame:
    """The prepared cohort in manifest order (the order the original folds were made in)."""
    return pd.read_csv(Path(original['output_dir']) / 'dataset_manifest.csv')


def enhancement_provenance(records: pd.DataFrame, settings: dict) -> dict:
    from .improved_run import scan_signature
    source = Path(__file__).parent
    provenance = {'patients': records.patient_id.tolist(),
                  'scans': {r.patient_id: [scan_signature(r.arterial_path), scan_signature(r.segmentation_path)]
                            for r in records.itertuples(index=False)},
                  'settings': enh.settings(settings),
                  'code': {n: fingerprint(source / n) for n in ('enhancement_features.py', 'tumor_features.py',
                                                                'preprocessing.py')}}
    return json.loads(json.dumps(provenance))


def cached_enhancement_table(records: pd.DataFrame, settings: dict, out: Path, loader=None):
    """Reuse enhancement_features.csv only if its recorded provenance matches exactly."""
    path, meta = out / 'enhancement_features.csv', out / 'enhancement_provenance.json'
    expected = enhancement_provenance(records, settings)
    if path.exists() and meta.exists() and json.loads(meta.read_text()) == expected:
        return pd.read_csv(path), True
    table = enh.feature_table(records, settings, loader)
    table.to_csv(path, index=False)
    write_json(meta, expected)
    return table, False


def improved_tumor_table(records: pd.DataFrame, improved: dict, original: dict) -> pd.DataFrame:
    """Read outputs/improved_01/tumor_features.csv after checking it still matches its inputs."""
    from .improved_run import tumor_provenance
    from .tumor_features import FEATURES
    out = Path(improved['output_dir'])
    settings = {**improved.get('tumor_features', {}), 'tumor_label': original['preprocessing']['tumor_label']}
    stored = json.loads((out / 'tumor_features_provenance.json').read_text())
    expected = tumor_provenance(records.sort_values('patient_id').reset_index(drop=True), settings)
    if stored != expected:
        raise ValueError(f'{out}/tumor_features.csv no longer matches its scans, settings or code')
    return pd.read_csv(out / 'tumor_features.csv').set_index('patient_id')[FEATURES]


def improved_unest_matrix(improved: dict) -> pd.DataFrame:
    """Cached tile-pooled 1 mm UNEST vectors from outputs/improved_01 (read only)."""
    out = Path(improved['output_dir'])
    manifest = json.loads((out / 'unest_feature_manifest.json').read_text())
    vectors = []
    for pid in manifest['patient_ids']:
        with np.load(out / 'unest_cache' / f'{pid}_{manifest["key"]}.npz', allow_pickle=False) as data:
            vectors.append(data['features'])
    matrix = np.stack(vectors)
    if list(matrix.shape) != manifest['shape'] or not np.isfinite(matrix).all():
        raise ValueError('Cached UNEST features do not match their manifest')
    return pd.DataFrame(matrix, index=manifest['patient_ids'], columns=[f'unest_{i}' for i in range(matrix.shape[1])])


def model_frame(records: pd.DataFrame, enhancement: pd.DataFrame, tumor: pd.DataFrame,
                unest: pd.DataFrame) -> pd.DataFrame:
    """One row per patient (sorted by ID): clinical columns, tf_*, enhancement and unest_* inputs."""
    ids = sorted(records.patient_id)
    frame = records.set_index('patient_id').loc[ids].reset_index()
    for name, table in (('enhancement', enhancement.set_index('patient_id')), ('tumor', tumor), ('UNEST', unest)):
        if set(table.index) != set(ids):
            raise ValueError(f'{name} features do not cover exactly the cohort')
    enh_table = enhancement.set_index('patient_id').loc[ids, enh.FEATURES]
    tumor_table = tumor.loc[ids].add_prefix('tf_')
    parts = [frame, enh_table.reset_index(drop=True), tumor_table.reset_index(drop=True),
             unest.loc[ids].reset_index(drop=True)]
    return pd.concat(parts, axis=1)


def originals_oof(original: dict, records: pd.DataFrame) -> dict:
    """Three-type OOF probabilities of the finished original multitask models, sorted by patient ID."""
    from .updated_report import aggregate_updated
    run = Path(original['output_dir']) / 'runs' / original['run_id']
    result = {}
    for name in ORIGINALS:
        oof = aggregate_updated(run / name / 'primary' / 'multitask', records, original['training']['folds'])
        if oof is None:
            raise FileNotFoundError(f'No complete out-of-fold predictions for {name}')
        result[name] = (oof[0], oof[1][:, 0], np.asarray(oof[2]['subtype'], float))
    return result


def improved_oof(improved: dict) -> tuple[list, np.ndarray, np.ndarray]:
    data = json.loads((Path(improved['output_dir']) / 'oof_predictions.json').read_text())
    subtype = data['tasks'].index('subtype')
    return data['patient_ids'], np.asarray(data['labels'])[:, subtype], np.asarray(data['probabilities']['subtype'], float)


# ---------------------------------------------------------------- run

def run(config: dict, original: dict, improved: dict, loader=None, enhancement=None, tumor=None, unest=None,
        references=None) -> dict:
    """Run round 02 end to end and write its outputs; returns the summary that the report is made from."""
    out = output_directory(config, [original['output_dir'], improved['output_dir']])
    out.mkdir(parents=True, exist_ok=True)
    seed = config.get('seed', original['seed'])
    samples = config.get('bootstrap_samples', 1000)
    models = {**DEFAULTS, **config.get('models', {})}
    records = load_records(original)
    ids = sorted(records.patient_id)
    sorted_records = records.set_index('patient_id').loc[ids].reset_index()

    if enhancement is None:
        settings = {**config.get('enhancement', {}), 'tumor_label': original['preprocessing']['tumor_label']}
        enhancement, reused = cached_enhancement_table(sorted_records, settings, out, loader)
        LOG.info('SUBTYPE02 enhancement features %s', 'reused (inputs unchanged)' if reused else 'calculated')
    if tumor is None:
        tumor = improved_tumor_table(records, improved, original)
    if unest is None:
        unest = improved_unest_matrix(improved)
    frame = model_frame(records, enhancement, tumor, unest)
    check_inputs([c for c in frame.columns if c.startswith(('tf_', 'enh_', 'unest_')) or c == 'cortex_hu'])

    if references is None:
        references = {**originals_oof(original, records), 'improved_01': improved_oof(improved)}
    for name, (ref_ids, ref_labels, _) in references.items():
        if list(ref_ids) != ids or not np.array_equal(ref_labels, frame.subtype.to_numpy(int)):
            raise ValueError(f'{name} predictions cover different patients or labels')

    folds = frame.fold.to_numpy(int)
    summary = {'n': len(frame), 'class_counts': {c: int((frame.subtype == i).sum())
                                                 for i, c in enumerate(CLASSES['subtype'])},
               'cortex_sources': {str(k): int(v) for k, v in enhancement.cortex_source.value_counts().items()},
               'fallback_patients': enhancement.loc[enhancement.cortex_source.ne(enh.CORTEX), 'patient_id'].tolist(),
               'undefined_ratio_patients': enhancement.loc[enhancement.enh_mean_ratio.isna(), 'patient_id'].tolist(),
               'baseline': {}, 'ours': {}, 'references': {}, 'comparisons': {}, 'selection': {}, 'repeats': {},
               'settings': {'models': models, 'bootstrap_samples': samples, 'seed': seed,
                            'enhancement': enh.settings(config.get('enhancement')),
                            'repeat_split_seeds': config['repeat_split_seeds']}}

    # Part 1: clear-cell vs other from the saved three-type out-of-fold predictions.
    y_binary = target_labels(frame.subtype, 'clear_cell_vs_other')
    for name, (_, _, p) in references.items():
        summary['baseline'][name] = value_with_ci(y_binary, collapse(p), samples, seed)
    LOG.info('SUBTYPE02 baseline done')

    # Part 3: nested models on the original folds, both targets.
    oof, selection_rows = {}, []
    for target, classes in TARGETS.items():
        y = target_labels(frame.subtype, target)
        p, log = nested_predictions(frame, y, folds, len(classes), models, seed)
        oof[target] = p
        selection_rows += [{'target': target, **row} for row in log]
        summary['ours'][target] = {**evaluate(y, p, classes), 'ci': value_with_ci(y, p, samples, seed)}
        summary['selection'][target] = {str(k): int(v) for k, v in pd.Series([r['chosen'] for r in log]).value_counts().items()}
        summary['references'][target] = {n: evaluate(y, scores_for(r[2], target), classes) for n, r in references.items()}
        summary['comparisons'][target] = {n: paired(y, p, scores_for(r[2], target), samples, seed)
                                          for n, r in references.items()}
        LOG.info('SUBTYPE02 original folds %s AUROC %.3f', target, summary['ours'][target]['auroc'])
    pd.DataFrame(selection_rows).to_csv(out / 'model_selection.csv', index=False)
    write_json(out / 'oof_predictions.json', {'patient_ids': ids, 'subtype': frame.subtype.tolist(),
                                             'folds': folds.tolist(), 'targets': TARGETS,
                                             'probabilities': {t: p.tolist() for t, p in oof.items()}})

    # Robustness: the same procedure on other patient splits made the same way as the original folds.
    manifest_order = records.patient_id.tolist()
    reproduced = np.array_equal(balanced_folds(records, original['training']['folds'], original['seed']),
                                records.fold.to_numpy(int))
    summary['original_folds_reproduced'] = bool(reproduced)
    repeat_rows = []
    for split_seed in config['repeat_split_seeds']:
        assignment = pd.Series(balanced_folds(records, original['training']['folds'], split_seed),
                               index=manifest_order).loc[ids].to_numpy(int)
        for target, classes in TARGETS.items():
            y = target_labels(frame.subtype, target)
            p, log = nested_predictions(frame, y, assignment, len(classes), models, seed)
            m = evaluate(y, p, classes)
            repeat_rows.append({'split_seed': split_seed, 'target': target, **{k: m[k] for k in METRICS},
                                'chosen': '; '.join(f'{k} {v}' for k, v in
                                                    pd.Series([r['chosen'] for r in log]).value_counts().items())})
            LOG.info('SUBTYPE02 split %s %s AUROC %.3f', split_seed, target, m['auroc'])
    repeats = pd.DataFrame(repeat_rows)
    repeats.to_csv(out / 'repeated_splits.csv', index=False)
    for target in TARGETS:
        rows = repeats.loc[repeats.target.eq(target)]
        summary['repeats'][target] = {m: {'mean': float(rows[m].mean()), 'min': float(rows[m].min()),
                                          'max': float(rows[m].max())} for m in METRICS}
    write_json(out / 'summary.json', summary)
    (out / 'report.md').write_text(report(summary) + '\n')
    LOG.info('SUBTYPE02 report written to %s', out / 'report.md')
    return summary


# ---------------------------------------------------------------- report

def _f(x, signed=False) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return 'n/a'
    return f'{x:+.3f}' if signed else f'{x:.3f}'


def _ci(entry, signed=False) -> str:
    lo, hi = entry.get('lower'), entry.get('upper')
    return f'({_f(lo, signed)} to {_f(hi, signed)})' if lo is not None and hi is not None else '(no CI)'


def _table(header: list[str], rows: list[list]) -> str:
    return '\n'.join(['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header),
                      *['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows]])


LABELS = {'resnet18': 'resnet18 (original)', 'unest_frozen': 'unest_frozen (original)',
          'clinical_only': 'clinical_only (original)', 'improved_01': 'improved_01 (ours, previous round)'}


def report(s: dict) -> str:
    cfg = s['settings']
    target_title = {'three_type': 'Three subtypes (clear-cell, papillary, chromophobe)',
                    'clear_cell_vs_other': 'Clear-cell vs other (papillary + chromophobe)'}
    blocks = ['# Subtype round 02: enhancement features (same 183 patients)',
              '**Read this first.** This round was planned after seeing the first subtype results on these same '
              f'{s["n"]} patients. It was run once, as planned, with no changes after seeing its results, but because '
              'the plan was informed by earlier results on the same data, any gain here needs confirming on other '
              'patients before it is believed.',
              f'Cohort: {s["n"]} patients ({", ".join(f"{k} {v}" for k, v in s["class_counts"].items())}). '
              'No new data. Original models, features, folds and outputs were not changed.']

    blocks += ['## Part 1. Baseline: clear-cell vs other from saved out-of-fold predictions',
               'Scores for every model here come from its saved three-type out-of-fold probabilities: '
               'P(other) = P(papillary) + P(chromophobe); a patient is called "other" when P(other) > P(clear-cell). '
               'Nothing was retrained. 95% CIs are percentile patient-bootstrap intervals '
               f'({cfg["bootstrap_samples"]} resamples).',
               _table(['model', 'AUROC (95% CI)', 'macro-F1 (95% CI)', 'balanced accuracy (95% CI)'],
                      [[LABELS[n], *[f'{_f(v[m]["value"])} {_ci(v[m])}' for m in METRICS]]
                       for n, v in s['baseline'].items()])]

    e = cfg['enhancement']
    sources = s['cortex_sources']
    blocks += ['## Part 2. Enhancement features',
               f'Computed on the original CT and mask resampled to {e["spacing_mm"]} mm (the improved-stage grid). '
               f'Normal cortex: tumor-bearing kidney voxels within {e["cortex_depth_mm"]} mm of the kidney\'s outer '
               f'surface and more than {e["tumor_exclusion_mm"]} mm from the tumor; reference = median HU. '
               f'Fallback when under {e["min_cortex_voxels"]} voxels: all kidney voxels more than '
               f'{e["tumor_exclusion_mm"]} mm from the tumor. Features: tumor mean / cortex, tumor p90 / cortex, '
               'tumor mean - cortex, tumor p90 - cortex, mean of the brightest 10% / cortex, mean of tumor voxels '
               f'>= {e["nondark_hu"]:g} HU / cortex, tumor HU SD / cortex, cortex HU. Ratios are left undefined '
               '(then median-imputed inside the training folds) when the cortex HU is not positive.',
               f'Cortex reference used: {", ".join(f"{k}: {v}" for k, v in sources.items())}. '
               f'Fallback or no reference: {", ".join(s["fallback_patients"]) or "none"}. '
               f'Undefined ratios: {", ".join(s["undefined_ratio_patients"]) or "none"}. '
               'Per-patient values and the rule used are in enhancement_features.csv.']

    blocks += ['## Part 3. Subtype models (one planned round)',
               'Candidates: ' + '; '.join(NAMES[c] for c in CANDIDATES) + '. L2 logistic regression, C = '
               f'{cfg["models"]["C"]}, balanced class weights; UNEST = whitened PCA-{cfg["models"]["pca_components"]} '
               'of the cached 1 mm improved_01 UNEST features; tumor = improved_01 tumor measurements. Original outer '
               f'folds. Choice by {cfg["models"]["inner_repeats"]} x {cfg["models"]["inner_folds"]}-fold inner CV on '
               f'training patients only; clinical is kept unless another candidate gains >= '
               f'{cfg["models"]["min_auroc_gain"]} inner AUROC. All transforms fit on training patients only. '
               'Argmax predictions, no threshold tuning. For clear-cell vs other the original and improved_01 scores '
               'are taken from their three-type probabilities (as in Part 1); ours are trained on the binary target.']
    for target, classes in TARGETS.items():
        ours = s['ours'][target]
        blocks.append(f'### {target_title[target]}')
        blocks.append('Main result: AUROC difference, ours minus each reference, with paired patient-bootstrap '
                      '95% CIs (models fixed).')
        rows = []
        for name in MAIN_REFERENCES + [n for n in s['comparisons'][target] if n not in MAIN_REFERENCES]:
            c = s['comparisons'][target][name]
            rows.append([LABELS[name], *[f'{_f(c[m]["ours"])} vs {_f(c[m]["theirs"])}: {_f(c[m]["difference"], True)} '
                                         f'{_ci(c[m], True)}' for m in METRICS]])
        blocks.append(_table(['reference', 'AUROC ours vs ref: diff (95% CI)', 'macro-F1 ours vs ref: diff (95% CI)',
                              'balanced accuracy ours vs ref: diff (95% CI)'], rows))
        blocks.append(_table(['model', 'AUROC', 'macro-F1', 'balanced accuracy',
                              *[f'recall {c}' for c in classes]],
                             [['subtype_02 (ours, this round)', *[_f(ours[m]) for m in METRICS],
                               *[_f(ours['recall'][c]) for c in classes]]] +
                             [[LABELS[n], *[_f(r[m]) for m in METRICS], *[_f(r['recall'][c]) for c in classes]]
                              for n, r in s['references'][target].items()]))
        blocks.append('Our values with their own 95% CIs: ' + '; '.join(
            f'{m} {_f(ours["ci"][m]["value"])} {_ci(ours["ci"][m])}' for m in METRICS) + '.')
        cm = ours['confusion_matrix']
        blocks.append('Confusion matrix, subtype_02 (rows = true, columns = predicted):\n\n' +
                      _table(['true \\ predicted', *classes], [[c, *cm[i]] for i, c in enumerate(classes)]))
        blocks.append('Model chosen in the outer folds: ' + '; '.join(
            f'{NAMES[k]} {v}/{sum(s["selection"][target].values())}' for k, v in s['selection'][target].items()) + '.')

    blocks += ['### How much is luck: the same procedure on 5 other patient splits',
               f'Same nested procedure, new 5-fold splits made by the same stratification as the original folds '
               f'(seeds {", ".join(map(str, cfg["repeat_split_seeds"]))}). '
               f'The original folds are reproduced by this method with the original seed: '
               f'{"yes" if s["original_folds_reproduced"] else "no"}.',
               _table(['target', 'metric', 'original folds', 'mean of 5 other splits', 'range (min to max)'],
                      [[t, m, _f(s['ours'][t][m]), _f(s['repeats'][t][m]['mean']),
                        f'{_f(s["repeats"][t][m]["min"])} to {_f(s["repeats"][t][m]["max"])}']
                       for t in TARGETS for m in METRICS]),
               'Per-split results and choices are in repeated_splits.csv.']

    blocks += ['## Limitations',
               'Planned after seeing earlier results on the same patients (see top), so this is not an independent '
               'test. Small minority classes (papillary and chromophobe, about 20 patients each) give wide CIs. '
               'Single-phase CT; enhancement is relative to the same scan\'s cortex, not a true multiphase measure. '
               'Feasibility study only.']
    return '\n\n'.join(blocks)
