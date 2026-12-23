"""Binary subtype round 04: retrain the ORIGINAL models with subtype as clear-cell vs other.

The only change from the original run is that the subtype head has two classes
(clear_cell_rcc, other = papillary + chromophobe). Training reuses the unchanged
original code path (src.updated_train.fit_updated) with the original folds,
seed, inputs, architecture, loss, class weighting, epochs and early stopping:
the shared CLASSES['subtype'] list is set to two classes only while this round
trains or reads its own predictions, and is always restored afterwards. Grade,
necrosis and stage are unchanged. Reads the original outputs and
outputs/subtype_02 and writes only to its own output directory.
"""
import copy
import hashlib
import json
import logging
import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .updated_data import CLASSES, TASKS
from .utils import fingerprint, write_json

LOG = logging.getLogger('renal_binary04')

BINARY = ['clear_cell_rcc', 'other']
THREE = ['clear_cell_rcc', 'papillary', 'chromophobe']
MODELS = ['unest_frozen', 'resnet18', 'clinical_only']
METRICS = ['auroc', 'macro_f1', 'balanced_accuracy', 'recall_0', 'recall_1']
OTHER_TASKS = ['grade', 'necrosis', 'stage']


@contextmanager
def binary_subtype_classes():
    """Make the subtype head and metrics two-class for the duration of the block."""
    if list(CLASSES['subtype']) != THREE:
        raise RuntimeError(f'Unexpected subtype classes before switching: {CLASSES["subtype"]}')
    CLASSES['subtype'] = list(BINARY)
    try:
        yield
    finally:
        CLASSES['subtype'] = list(THREE)


def binary_records(records: pd.DataFrame) -> pd.DataFrame:
    """Same patients and columns; subtype 0 = clear-cell, 1 = papillary or chromophobe."""
    if (records.subtype < 0).any() or not set(records.subtype) <= {0, 1, 2}:
        raise ValueError('Every patient must have a three-type subtype label')
    out = records.copy()
    out['subtype'] = (records.subtype > 0).astype(int)
    return out


def training_config(original: dict, settings: dict) -> dict:
    """The original training config with only output_dir and run_id changed."""
    config = copy.deepcopy(original)
    config['output_dir'] = settings['output_dir']
    config['run_id'] = settings['run_id']
    return config


def check_separate(out: Path, protected: list) -> None:
    out = Path(out).resolve()
    for other in protected:
        other = Path(other).resolve()
        if out == other or other in out.parents or out in other.parents:
            raise ValueError(f'output_dir {out} must be separate from {other}')


def saved_unest_features(original: dict, records: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """The original frozen UNEST feature matrix, only if it still matches its checkpoint, code and patients."""
    out = Path(original['output_dir'])
    manifest = json.loads((out / 'feature_manifest.json').read_text())
    audit = json.loads((out / 'checkpoint_load_audit.json').read_text())
    checkpoint = Path(original['bundle']) / 'models' / 'model.pt'
    problems = []
    if fingerprint(checkpoint) != audit['checkpoint_sha256']:
        problems.append('UNEST checkpoint file changed')
    expected = {'checkpoint_sha256': audit['checkpoint_sha256'], 'preprocessing': original['preprocessing'],
                'views': original['train_views'], 'seed': original['seed'],
                'pooling_source': fingerprint('src/updated_models.py'), 'augment_source': fingerprint('src/updated_data.py')}
    if json.loads(json.dumps(expected)) != manifest['schema']:
        problems.append('feature schema (checkpoint, preprocessing, views, seed or code) changed')
    if manifest['patient_ids'] != records.patient_id.tolist():
        problems.append('patients or their order changed')
    matrix = np.load(out / 'frozen_features.npy')
    if hashlib.sha256(matrix.tobytes()).hexdigest() != manifest['matrix_sha256'] or list(matrix.shape) != manifest['shape']:
        problems.append('saved feature matrix differs from its manifest')
    if problems:
        raise ValueError('Saved UNEST features cannot be reused: ' + '; '.join(problems))
    return matrix, {'reused': True, 'source': str(out / 'frozen_features.npy'), 'matrix_sha256': manifest['matrix_sha256'],
                    'shape': manifest['shape'], 'checks': 'checkpoint file, schema, code fingerprints, patients, matrix hash'}


def prepare_output(settings: dict, original: dict, protected: list) -> Path:
    """Create the output folder with an identical copy of the original splits.csv (same split hash)."""
    out = Path(settings['output_dir'])
    check_separate(out, protected)
    out.mkdir(parents=True, exist_ok=True)
    source, target = Path(original['output_dir']) / 'splits.csv', out / 'splits.csv'
    if not target.exists():
        shutil.copyfile(source, target)
    if fingerprint(target) != fingerprint(source):
        raise ValueError('splits.csv differs from the original run')
    return out


def train(settings: dict, original: dict, records: pd.DataFrame, features: np.ndarray, resume: bool = False) -> Path:
    """15 fold runs: each model, primary multitask, original folds, binary subtype head."""
    from .updated_train import fit_updated
    config = training_config(original, settings)
    run = Path(config['output_dir']) / 'runs' / config['run_id']
    run.mkdir(parents=True, exist_ok=True)
    stored = run / 'config.json'
    if stored.exists() and json.loads(stored.read_text()) != config:
        raise ValueError('Run configuration changed')
    write_json(stored, config)
    data = binary_records(records)
    jobs = [(m, f) for m in settings.get('models', MODELS) for f in range(original['training']['folds'])]
    write_json(run / 'experiment_plan.json', {'jobs': [{'backbone': m, 'variant': 'primary', 'tasks': TASKS, 'fold': f}
                                                       for m, f in jobs], 'subtype_classes': BINARY})
    for number, (backbone, fold) in enumerate(jobs):
        write_json(run / 'status.json', {'stage': 'training', 'job': number + 1, 'total': len(jobs),
                                         'backbone': backbone, 'fold': fold})
        with binary_subtype_classes():
            fit_updated(data, features, config, run, backbone, 'primary', TASKS, fold, resume)
    write_json(run / 'status.json', {'stage': 'complete', 'completed_fold_runs': len(jobs)})
    return run


def collect(run: Path, records: pd.DataFrame, folds: int, models=MODELS, binary: bool = True) -> dict:
    """Out-of-fold (ids, labels, probabilities) per model, read with the matching subtype classes."""
    from .updated_report import aggregate_updated
    result = {}
    for model in models:
        if binary:
            with binary_subtype_classes():
                oof = aggregate_updated(run / model / 'primary' / 'multitask', binary_records(records), folds)
        else:
            oof = aggregate_updated(run / model / 'primary' / 'multitask', records, folds)
        if oof is None:
            raise FileNotFoundError(f'Incomplete out-of-fold predictions for {model} in {run}')
        result[model] = oof
    return result


# ------------------------------------------------------------------ metrics

def binary_scores(y, p) -> dict:
    """Two-class metrics from class probabilities: AUROC of class 1, argmax predictions."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    predicted = p.argmax(1)
    recall = [float(np.mean(predicted[y == c] == c)) if (y == c).any() else np.nan for c in (0, 1)]
    precision = [float(np.mean(y[predicted == c] == c)) if (predicted == c).any() else 0.0 for c in (0, 1)]
    f1 = [2 * a * b / (a + b) if a + b > 0 and np.isfinite(b) else 0.0 for a, b in zip(precision, recall)]
    return {'auroc': float(roc_auc_score(y, p[:, 1])) if 0 < y.sum() < len(y) else np.nan,
            'macro_f1': float(np.mean(f1)), 'balanced_accuracy': float(np.nanmean(recall)),
            'recall_0': recall[0], 'recall_1': recall[1]}


def collapse(p3) -> np.ndarray:
    p = np.asarray(p3, float)
    return np.stack([p[:, 0], p[:, 1] + p[:, 2]], axis=1)


def bootstrap(y, first, second=None, samples=1000, seed=2026) -> dict:
    """Percentile patient-bootstrap 95% CIs of a model's metrics, or of first - second (paired)."""
    y = np.asarray(y, int)
    rng = np.random.default_rng(seed)
    values = {m: [] for m in METRICS}
    for _ in range(samples):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        a = binary_scores(y[idx], first[idx])
        b = binary_scores(y[idx], second[idx]) if second is not None else None
        for m in METRICS:
            v = a[m] - b[m] if b is not None else a[m]
            if np.isfinite(v):
                values[m].append(v)
    return {m: {'lower': float(np.percentile(v, 2.5)) if v else None, 'upper': float(np.percentile(v, 97.5)) if v else None,
                'valid_replicates': len(v)} for m, v in values.items()}


def compare(y, ours, theirs, samples, seed) -> dict:
    a, b = binary_scores(y, ours), binary_scores(y, theirs)
    ci_a, ci_b, ci_d = bootstrap(y, ours, None, samples, seed), bootstrap(y, theirs, None, samples, seed), \
        bootstrap(y, ours, theirs, samples, seed)
    return {m: {'ours': a[m], 'ours_ci': ci_a[m], 'theirs': b[m], 'theirs_ci': ci_b[m], 'difference': a[m] - b[m],
                'difference_ci': ci_d[m]} for m in METRICS}


# ------------------------------------------------------------------ evaluation and report

def evaluate(records: pd.DataFrame, new: dict, originals: dict, subtype02: tuple, samples: int, seed: int) -> dict:
    """All comparisons. new/originals: model -> (ids, labels, probabilities); subtype02: (ids, binary labels, p)."""
    ids = sorted(records.patient_id)
    three = records.set_index('patient_id').loc[ids, 'subtype'].to_numpy(int)
    y = (three > 0).astype(int)
    if list(subtype02[0]) != ids or not np.array_equal(subtype02[1], y):
        raise ValueError('subtype_02 predictions cover different patients or labels')
    summary = {'n': len(ids), 'clear_cell': int((y == 0).sum()), 'other': int((y == 1).sum()),
               'vs_own_three_type': {}, 'vs_subtype02': {}, 'other_tasks': {}}
    for model in new:
        n_ids, n_labels, n_p = new[model]
        o_ids, o_labels, o_p = originals[model]
        if list(n_ids) != ids or list(o_ids) != ids:
            raise ValueError(f'{model}: predictions are not aligned with the cohort')
        if not np.array_equal(n_labels[:, 0], y) or not np.array_equal(o_labels[:, 0], three):
            raise ValueError(f'{model}: subtype labels differ')
        if not np.array_equal(n_labels[:, 1:], o_labels[:, 1:]):
            raise ValueError(f'{model}: grade, necrosis or stage labels differ')
        ours = np.asarray(n_p['subtype'], float)
        summary['vs_own_three_type'][model] = compare(y, ours, collapse(o_p['subtype']), samples, seed)
        summary['vs_subtype02'][model] = compare(y, ours, np.asarray(subtype02[2], float), samples, seed)
        summary['other_tasks'][model] = {}
        for task in OTHER_TASKS:
            column = TASKS.index(task)
            valid = n_labels[:, column] >= 0
            summary['other_tasks'][model][task] = compare(n_labels[valid, column], np.asarray(n_p[task], float)[valid],
                                                          np.asarray(o_p[task], float)[valid], samples, seed)
            summary['other_tasks'][model][task]['valid_n'] = int(valid.sum())
    return summary


def _f(x, signed=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return 'n/a'
    return f'{x:+.3f}' if signed else f'{x:.3f}'


def _ci(ci, signed=False):
    return f'({_f(ci["lower"], signed)} to {_f(ci["upper"], signed)})' if ci['lower'] is not None else '(no CI)'


def _table(header, rows):
    return '\n'.join(['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header),
                      *['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]])


METRIC_NAMES = {'auroc': 'AUROC', 'macro_f1': 'macro-F1', 'balanced_accuracy': 'balanced accuracy',
                'recall_0': 'recall clear-cell', 'recall_1': 'recall other'}
TASK_METRIC_NAMES = {'auroc': 'AUROC', 'macro_f1': 'macro-F1', 'balanced_accuracy': 'balanced accuracy'}


def _comparison_table(block: dict, ours: str, theirs: str, metrics=METRICS, names=METRIC_NAMES) -> list:
    rows = []
    for model, c in block.items():
        for m in metrics:
            rows.append([model, names[m], f'{_f(c[m]["ours"])} {_ci(c[m]["ours_ci"])}',
                         f'{_f(c[m]["theirs"])} {_ci(c[m]["theirs_ci"])}',
                         f'{_f(c[m]["difference"], True)} {_ci(c[m]["difference_ci"], True)}'])
    return ['model', 'metric', ours, theirs, 'difference (95% CI)'], rows


def report(summary: dict, info: dict) -> str:
    blocks = ['# Binary subtype round 04: original models retrained with clear-cell vs other',
              'One planned run. The original resnet18, unest_frozen and clinical_only primary multitask models were '
              f'retrained (5 folds each, {info["fold_runs"]} runs) with the subtype head changed from 3 classes to 2: '
              f'clear-cell ({summary["clear_cell"]}) vs other = papillary + chromophobe ({summary["other"]}). Same '
              f'{summary["n"]} patients, nobody removed. Everything else is the original run\'s: folds (identical '
              'splits.csv), seed, inputs, architecture, loss, class weighting, epochs and early stopping, through the '
              'unchanged original training code. Grade, necrosis and stage are unchanged. Early stopping still uses '
              'the mean validation macro-F1 over the four tasks, so with a two-class subtype head the stopping epoch '
              'can differ from the original run; that follows from the one change.',
              f'UNEST features: {"reused from the original run after checking " + info["features"]["checks"] if info["features"]["reused"] else "recomputed"}.',
              'Predictions are argmax; no thresholds were tuned. 95% CIs are percentile patient-bootstrap intervals '
              f'({info["bootstrap_samples"]} resamples); differences use a paired bootstrap (same resampled patients '
              'for both models, models fixed). This round, like subtype_02, was planned after seeing earlier results '
              'on these same patients, so any gain needs confirming on other patients.',
              '## 1. Each model trained on yes/no vs the same model\'s three-type answers turned into yes/no',
              'Three-type answers are turned into yes/no from the original saved out-of-fold probabilities: '
              'P(other) = P(papillary) + P(chromophobe); "other" when P(other) > P(clear-cell).']
    header, rows = _comparison_table(summary['vs_own_three_type'], 'trained yes/no (95% CI)',
                                     'original three-type → yes/no (95% CI)')
    blocks.append(_table(header, rows))
    blocks += ['## 2. Each model trained on yes/no vs the subtype_02 yes/no model',
               'subtype_02 = our clear-cell vs other model from outputs/subtype_02 (same patients, same original folds).']
    header, rows = _comparison_table(summary['vs_subtype02'], 'trained yes/no (95% CI)', 'subtype_02 (95% CI)')
    blocks.append(_table(header, rows))
    blocks += ['## 3. Did grade, necrosis and stage change?',
               'Same model, retrained with the binary subtype head, vs the original run, on each task\'s observed '
               'labels.']
    rows = []
    for model, tasks in summary['other_tasks'].items():
        for task, c in tasks.items():
            for m in TASK_METRIC_NAMES:
                rows.append([model, task, c['valid_n'], TASK_METRIC_NAMES[m], _f(c[m]['theirs']), _f(c[m]['ours']),
                             f'{_f(c[m]["difference"], True)} {_ci(c[m]["difference_ci"], True)}'])
    blocks.append(_table(['model', 'task', 'n', 'metric', 'original', 'retrained', 'difference (95% CI)'], rows))
    blocks.append('## Training\n\n' + _table(['model', 'fold', 'epochs run', 'best validation macro-F1'],
                                              info['training_rows']))
    return '\n\n'.join(blocks)


def training_rows(run: Path, models=MODELS, folds: int = 5) -> list:
    rows = []
    for model in models:
        for fold in range(folds):
            history = pd.read_csv(run / model / 'primary' / 'multitask' / f'fold_{fold}' / 'training_metrics.csv')
            rows.append([model, fold, len(history), f'{history.validation_macro_f1.max():.3f}'])
    return rows


def subtype02_binary(directory) -> tuple:
    data = json.loads((Path(directory) / 'oof_predictions.json').read_text())
    labels = (np.asarray(data['subtype']) > 0).astype(int)
    return data['patient_ids'], labels, np.asarray(data['probabilities']['clear_cell_vs_other'], float)


def run(settings: dict, original: dict) -> dict:
    """Train the 15 runs, compare and write report.md. Returns the summary."""
    samples, seed = settings.get('bootstrap_samples', 1000), original['seed']
    protected = [original['output_dir'], settings['subtype02_dir'], settings['improved_dir']]
    out = prepare_output(settings, original, protected)
    records = pd.read_csv(Path(original['output_dir']) / 'dataset_manifest.csv')
    features, feature_info = saved_unest_features(original, records)
    LOG.info('BINARY04 UNEST features reused (%s)', feature_info['matrix_sha256'][:12])
    run_dir = train(settings, original, records, features)
    folds = original['training']['folds']
    models = settings.get('models', MODELS)
    new = collect(run_dir, records, folds, models, binary=True)
    original_run = Path(original['output_dir']) / 'runs' / original['run_id']
    originals = collect(original_run, records, folds, models, binary=False)
    summary = evaluate(records, new, originals, subtype02_binary(settings['subtype02_dir']), samples, seed)
    info = {'fold_runs': len(models) * folds, 'features': feature_info, 'bootstrap_samples': samples,
            'training_rows': training_rows(run_dir, models, folds)}
    write_json(out / 'summary.json', {'summary': summary, 'info': info})
    (out / 'report.md').write_text(report(summary, info) + '\n')
    LOG.info('BINARY04 report written to %s', out / 'report.md')
    return summary
