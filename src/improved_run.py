"""Improved stage: tumor + 1 mm UNEST features, per-task nested models, paired comparison.

Reads the finished updated four-task cohort and runs, never writes to them, and
writes only to its own output directory (configs/improved.yaml).
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .improved_models import check_inputs, coefficients, final_model, macro_auroc, nested_predictions
from .metrics import bootstrap
from .tumor_features import FEATURES, feature_table
from .updated_data import CLASSES, TASKS
from .updated_report import aggregate_updated
from .updated_train import task_metrics
from .utils import fingerprint, write_json

LOG = logging.getLogger('renal_improved')
METRICS = ['auroc', 'macro_f1', 'balanced_accuracy']
COMPARE_WITH = ['unest_frozen', 'resnet18', 'clinical_only']
SECTION_TITLE = '## G. Improved stage (per-task models; old vs new)'
VERDICT_TITLE = '## Final verdict: original vs improved'
FINAL_MODELS = 'final_models/improved_models.joblib'


def load_config(path) -> dict:
    return json.loads(Path(path).read_text())


def output_directory(improved: dict, original: dict) -> Path:
    """The improved output directory; refuses to share or nest with the original outputs."""
    out = Path(improved['output_dir']).resolve()
    original_out = Path(original['output_dir']).resolve()
    if out == original_out or original_out in out.parents or out in original_out.parents:
        raise ValueError(f'Improved output_dir {out} must be separate from the original outputs {original_out}')
    return out


def scan_signature(path) -> list:
    """Size and modification time of a scan file, or of every file in a DICOM directory."""
    path = Path(path)
    if path.is_file():
        return [path.name, path.stat().st_size, path.stat().st_mtime_ns]
    if path.is_dir():
        return sorted([str(f.relative_to(path)), f.stat().st_size, f.stat().st_mtime_ns]
                      for f in path.rglob('*') if f.is_file())
    return ['missing', str(path)]


def tumor_provenance(records: pd.DataFrame, settings: dict) -> dict:
    """Everything tumor_features.csv depends on: patients, scan files, settings and code."""
    from .tumor_features import settings as merged_settings
    source = Path(__file__).parent
    provenance = {'patients': records.patient_id.tolist(),
                  'scans': {r.patient_id: [scan_signature(r.arterial_path), scan_signature(r.segmentation_path)]
                            for r in records.itertuples(index=False)},
                  'settings': merged_settings(settings),
                  'code': {name: fingerprint(source / name) for name in ('tumor_features.py', 'preprocessing.py')}}
    return json.loads(json.dumps(provenance))  # normalise tuples/numbers for comparison


def cached_tumor_table(records: pd.DataFrame, settings: dict, out: Path, loader=None) -> tuple[pd.DataFrame, bool]:
    """Reuse tumor_features.csv only if its recorded provenance matches exactly; else recalculate."""
    path, meta = out / 'tumor_features.csv', out / 'tumor_features_provenance.json'
    expected = tumor_provenance(records, settings)
    if path.exists() and meta.exists() and json.loads(meta.read_text()) == expected:
        return pd.read_csv(path), True
    table = feature_table(records, settings, loader)
    table.to_csv(path, index=False)
    write_json(meta, expected)
    return table, False


def decide(rows: pd.DataFrame, max_drop: float) -> dict:
    """Per task: 'use improved' only if no metric drops more than max_drop versus any original
    and the improved AUROC is higher than the best original AUROC for that task."""
    decisions = {}
    for task in TASKS:
        task_rows = rows.loc[rows.task.eq(task)] if len(rows) else rows
        if not len(task_rows):
            decisions[task] = {'decision': 'keep original', 'reason': 'no finished original run to compare with'}
            continue
        drops = task_rows.loc[task_rows.difference < -max_drop]
        if len(drops):
            worst = drops.sort_values('difference').iloc[0]
            decisions[task] = {'decision': 'keep original',
                               'reason': f'{worst.metric} drops {worst.difference:+.3f} vs {worst.original}'}
        elif task_rows.difference.isna().any():
            decisions[task] = {'decision': 'keep original', 'reason': 'a metric is undefined'}
        else:
            auroc = task_rows.loc[task_rows.metric.eq('auroc')]
            best = auroc.sort_values('original_value', ascending=False).iloc[0] if len(auroc) else None
            if best is None or pd.isna(best.improved_value) or pd.isna(best.original_value):
                decisions[task] = {'decision': 'keep original', 'reason': 'AUROC is undefined'}
            elif best.improved_value <= best.original_value:
                decisions[task] = {'decision': 'keep original',
                                   'reason': f'AUROC {best.improved_value:.3f} is not higher than the best original '
                                             f'({best.original} {best.original_value:.3f})'}
            else:
                decisions[task] = {'decision': 'use improved',
                                   'reason': f'no metric drops more than {max_drop} vs any original and AUROC '
                                             f'{best.improved_value:.3f} beats the best original '
                                             f'({best.original} {best.original_value:.3f})'}
    return decisions


def compare(improved, originals: dict, samples: int, seed: int) -> pd.DataFrame:
    """Paired old-vs-new rows per original model, task and metric, with bootstrap 95% CIs."""
    ids, labels, probabilities = improved
    rows = []
    for name, original in originals.items():
        if original[0] != ids or not np.array_equal(original[1], labels):
            raise ValueError(f'Improved and {name} predictions cover different patients or labels')
        for task in TASKS:
            valid = labels[:, TASKS.index(task)] >= 0
            y = labels[valid, TASKS.index(task)]
            new = task_metrics(labels, {task: probabilities[task]})[task]
            old = task_metrics(labels, {task: original[2][task]})[task]
            ci = bootstrap(y, probabilities[task][valid], original[2][task][valid], samples=samples, seed=seed) \
                if samples else {}
            for metric in METRICS:
                a, b = new.get(metric), old.get(metric)
                rows.append({'task': task, 'metric': metric, 'original': name, 'original_value': b,
                             'improved_value': a, 'difference': a - b if a is not None and b is not None else np.nan,
                             'ci_lower': ci.get(metric, {}).get('lower'), 'ci_upper': ci.get(metric, {}).get('upper'),
                             'valid_n': int(valid.sum())})
    return pd.DataFrame(rows, columns=['task', 'metric', 'original', 'original_value', 'improved_value',
                                       'difference', 'ci_lower', 'ci_upper', 'valid_n'])


def run_improved(improved: dict, original: dict, no_unest: bool = False, tumor_table=None, unest=None,
                 encoder=None, loader=None) -> dict:
    """Run the improved stage end to end and write its outputs. Returns the decisions."""
    out = output_directory(improved, original)
    out.mkdir(parents=True, exist_ok=True)
    original_out = Path(original['output_dir'])
    run = original_out / 'runs' / original['run_id']
    records = pd.read_csv(original_out / 'dataset_manifest.csv').sort_values('patient_id').reset_index(drop=True)
    seed = improved.get('seed', original['seed'])

    if tumor_table is None:
        settings = {**improved.get('tumor_features', {}), 'tumor_label': original['preprocessing']['tumor_label']}
        tumor_table, reused = cached_tumor_table(records, settings, out, loader)
        LOG.info('IMPROVED tumor features %s', 'reused (inputs unchanged)' if reused else 'recalculated')
    tumor_table = tumor_table.set_index('patient_id').loc[records.patient_id, FEATURES]
    frame = records.copy()
    for column in FEATURES:
        frame[f'tf_{column}'] = tumor_table[column].to_numpy(float)
    if not no_unest:
        if unest is None:
            from .improved_features import extract_unest_features
            unest = extract_unest_features(records, improved, original, out, encoder, loader)
        ids, matrix = unest
        if list(ids) != records.patient_id.tolist():
            raise ValueError('UNEST features are not aligned with the cohort')
        frame = pd.concat([frame, pd.DataFrame(matrix, columns=[f'unest_{i}' for i in range(matrix.shape[1])])], axis=1)

    check_inputs([c for c in frame.columns if c.startswith(('tf_', 'unest_'))])
    probabilities, selection = nested_predictions(frame, improved.get('models', {}), seed)
    selection.to_csv(out / 'model_selection.csv', index=False)
    ids = records.patient_id.tolist()
    labels = records[TASKS].to_numpy(int)
    write_json(out / 'oof_predictions.json', {'patient_ids': ids, 'labels': labels.tolist(), 'classes': CLASSES,
               'tasks': TASKS, 'probabilities': {t: p.tolist() for t, p in probabilities.items()}})

    comparison = improved.get('comparison', {})
    folds = original['training']['folds']
    originals = {}
    for backbone in comparison.get('compare_with', COMPARE_WITH):
        result = aggregate_updated(run / backbone / 'primary' / 'multitask', records, folds)
        if result is not None:
            originals[backbone] = result
    rows = compare((ids, labels, probabilities), originals, comparison.get('bootstrap_samples', 1000), seed)
    rows.to_csv(out / 'comparison.csv', index=False)
    decisions = decide(rows, comparison.get('max_metric_drop', 0.01))
    write_json(out / 'decisions.json', {'decisions': decisions, 'originals_compared': sorted(originals),
               'unest_used': not no_unest, 'max_metric_drop': comparison.get('max_metric_drop', 0.01),
               'note': 'Inner-CV selection only; outer folds evaluated once. No threshold tuning.'})
    save_figures(out, labels, probabilities, originals)
    save_importance(out, frame, improved.get('models', {}))
    save_final_models(out, frame, improved, original, no_unest, decisions, seed)
    (out / 'summary.md').write_text('\n\n'.join(verdict_section(out) + report_section(out)) + '\n')
    LOG.info('IMPROVED decisions %s', {t: d['decision'] for t, d in decisions.items()})
    return decisions


def _table(frame: pd.DataFrame) -> str:
    def cell(x):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return ''
        return f'{x:.3f}' if isinstance(x, float) else str(x)
    return '\n'.join(['| ' + ' | '.join(frame.columns) + ' |', '|' + '---|' * len(frame.columns),
                      *['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in frame.itertuples(index=False)]])


def report_section(improved_dir) -> list[str]:
    """Markdown blocks for the research report: old vs new per task, CIs and model to use."""
    improved_dir = Path(improved_dir)
    decisions_path = improved_dir / 'decisions.json'
    if not decisions_path.exists() or not (improved_dir / 'comparison.csv').exists():
        return [SECTION_TITLE, f'The improved stage has not been run (no results in {improved_dir}). '
                'Run `python -m scripts.train_updated --improved-only` after the original runs finish.']
    summary = json.loads(decisions_path.read_text())
    rows = pd.read_csv(improved_dir / 'comparison.csv')
    blocks = [SECTION_TITLE,
              'Per-task L2 logistic regression on clinical features, 1 mm tumor features'
              + (' and PCA-20 of tiled 1 mm UNEST features' if summary['unest_used'] else ' (UNEST not used: --no-unest)')
              + ', with averages of these. The model for each task and outer fold is chosen by repeated inner CV on '
              'outer-training patients only; clinical is kept unless another gains at least 0.02 inner AUROC. '
              'Outer folds are the original ones, evaluated once. No threshold tuning.']
    if not len(rows):
        blocks.append('No finished original run was available to compare with, so the original models are kept.')
    else:
        rows['95% CI'] = [f'{lo:+.3f} to {hi:+.3f}' if pd.notna(lo) and pd.notna(hi) else ''
                          for lo, hi in zip(rows.ci_lower, rows.ci_upper)]
        shown = rows[['task', 'metric', 'original', 'original_value', 'improved_value', 'difference', '95% CI', 'valid_n']]
        blocks.append(_table(shown.rename(columns={'original': 'original model', 'original_value': 'original',
                                                   'improved_value': 'improved', 'difference': 'new - old'})))
    choice = pd.DataFrame([{'task': t, 'model to use': d['decision'], 'reason': d['reason']}
                           for t, d in summary['decisions'].items()])
    blocks += [_table(choice),
               f'"keep original" applies when any of AUROC, macro-F1 or balanced accuracy drops more than '
               f'{summary["max_metric_drop"]} versus any finished original model. CIs are paired patient bootstrap '
               'intervals of the difference with models fixed.']
    return blocks


def run_improved_stage(original: dict, improved_config_path='configs/improved.yaml', no_unest: bool = False) -> dict:
    """Run the improved stage after the original suite, then refresh the research report."""
    from .updated_report import generate_updated_report
    improved = load_config(improved_config_path)
    run = Path(original['output_dir']) / 'runs' / original['run_id']
    if not (run / 'config.json').exists():
        raise FileNotFoundError(f'No finished original run at {run}; run the original training first')
    decisions = run_improved(improved, original, no_unest=no_unest)
    generate_updated_report(original, run, bootstrap=False, improved_dir=improved['output_dir'])
    return decisions


def _roc_points(y: np.ndarray, probabilities: np.ndarray, classes: list[str]):
    """ROC for the positive class (binary) or the macro-averaged one-vs-rest ROC (multiclass)."""
    from sklearn.metrics import roc_curve
    if len(classes) == 2:
        fpr, tpr, _ = roc_curve(y == 1, probabilities[:, 1])
        return fpr, tpr
    grid = np.linspace(0, 1, 201)
    curves = []
    for c in range(len(classes)):
        if 0 < (y == c).sum() < len(y):
            fpr, tpr, _ = roc_curve(y == c, probabilities[:, c])
            curves.append(np.interp(grid, fpr, tpr))
    return grid, np.mean(curves, axis=0)


def save_figures(out: Path, labels: np.ndarray, probabilities: dict, originals: dict) -> None:
    """Per task: the evaluator's ROC/PR/calibration curves and confusion matrix for the new model,
    plus one ROC plot with the new model and every finished original model."""
    import matplotlib.pyplot as plt
    from .evaluator import figures
    for task in TASKS:
        valid = labels[:, TASKS.index(task)] >= 0
        y = labels[valid, TASKS.index(task)]
        directory = out / 'figures' / task
        figures(y, probabilities[task][valid], CLASSES[task], directory)
        fig, ax = plt.subplots(figsize=(5.5, 5))
        models = {'improved (new)': probabilities[task], **{f'{k} (original)': v[2][task] for k, v in originals.items()}}
        for name, p in models.items():
            fpr, tpr = _roc_points(y, p[valid], CLASSES[task])
            ax.plot(fpr, tpr, lw=2.2 if name.startswith('improved') else 1.4,
                    label=f'{name}  AUROC {macro_auroc(y, p[valid]):.3f}')
        ax.plot([0, 1], [0, 1], 'k:', lw=1)
        kind = 'positive class' if len(CLASSES[task]) == 2 else 'macro-average one-vs-rest'
        ax.set(xlabel='False positive rate', ylabel='Sensitivity', title=f'{task}: old vs new ROC ({kind}), n={len(y)}')
        ax.legend(fontsize=7, loc='lower right')
        fig.tight_layout()
        fig.savefig(directory / 'roc_old_vs_new.png', dpi=130)
        plt.close(fig)


def save_importance(out: Path, frame: pd.DataFrame, config: dict, top: int = 15) -> None:
    """Per task: CSV and bar chart of the largest clinical + tumor weights, averaged over outer folds."""
    import matplotlib.pyplot as plt
    directory = out / 'importance'
    directory.mkdir(parents=True, exist_ok=True)
    note = ('Standardized logistic-regression weights of the clinical + tumor model, averaged over outer folds. '
            'Associations in this cohort, not causes.')
    for task in TASKS:
        table = coefficients(frame, task, config)
        table['note'] = note
        table.to_csv(directory / f'{task}_importance.csv', index=False)
        if len(CLASSES[task]) == 2:
            shown = table.nlargest(top, 'abs_mean').iloc[::-1]
            values, xlabel = shown.mean_weight, f'mean weight (+ favours {CLASSES[task][1]})'
            errors = shown.sd_over_folds.fillna(0)
        else:
            shown = table.groupby(['feature', 'kind']).abs_mean.mean().reset_index().nlargest(top, 'abs_mean').iloc[::-1]
            values, xlabel, errors = shown.abs_mean, 'mean |weight| over classes', None
        fig, ax = plt.subplots(figsize=(7, 0.35 * len(shown) + 1.6))
        colours = np.where(shown.kind.eq('tumor'), '#1f77b4', '#7f7f7f')
        ax.barh([f.removeprefix('tf_') for f in shown.feature], values, xerr=errors, color=colours)
        ax.axvline(0, color='k', lw=.8)
        ax.set(xlabel=xlabel, title=f'{task}: largest weights (blue = tumor, grey = clinical)')
        fig.text(.01, .01, 'Associations, not causes.', fontsize=7)
        fig.tight_layout(rect=(0, .03, 1, 1))
        fig.savefig(directory / f'{task}_importance.png', dpi=130)
        plt.close(fig)


def save_final_models(out: Path, frame: pd.DataFrame, improved: dict, original: dict, no_unest: bool,
                      decisions: dict, seed: int) -> Path:
    """Refit the CV-chosen model per task on all labelled patients and save it with its transforms."""
    import joblib
    import sklearn
    models = {task: final_model(frame, task, improved.get('models', {}), seed) for task in TASKS}
    bundle = {'models': models, 'unest_used': not no_unest, 'decisions': decisions,
              'tumor_features': {**improved.get('tumor_features', {}), 'tumor_label': original['preprocessing']['tumor_label']},
              'unest': improved.get('unest', {}),
              'original': {k: original[k] for k in ('preprocessing', 'qc', 'bundle')},
              'sklearn_version': sklearn.__version__}
    path = out / FINAL_MODELS
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    write_json(path.with_name('final_models.json'), {
        'tasks': {t: {'chosen': m['chosen'], 'cv_auroc': m['cv_auroc'], 'train_n': m['train_n']} for t, m in models.items()},
        'selection': 'repeated stratified CV over all labelled patients; outer-fold scores not used',
        'unest_used': not no_unest, 'sklearn_version': sklearn.__version__})
    return path


MODEL_NAMES = {'clinical': 'clinical data only (no imaging)', 'clinical_tumor': 'clinical + tumor measurements',
               'unest_pca': 'UNEST imaging features', 'avg_clinical_clinical_tumor': 'average of clinical and clinical + tumor',
               'avg_clinical_unest': 'average of clinical and UNEST', 'avg_clinical_tumor_unest': 'average of clinical + tumor and UNEST',
               'avg_all': 'average of clinical, clinical + tumor and UNEST'}


def outer_fold_choices(improved_dir) -> dict:
    """Per task, a plain description of the model chosen in each outer fold."""
    path = Path(improved_dir) / 'model_selection.csv'
    if not path.exists():
        return {}
    log = pd.read_csv(path)
    result = {}
    for task, rows in log.groupby('task'):
        counts = rows.chosen.value_counts()
        folds = len(rows)
        if set(counts.index) == {'clinical'}:
            result[task] = f'clinical data only, no imaging (all {folds} folds)'
        else:
            result[task] = '; '.join(f'{MODEL_NAMES.get(name, name)} {n}/{folds}' for name, n in counts.items())
    return result


def verdict(improved_dir) -> tuple[pd.DataFrame | None, str]:
    """Per-task verdict table and one overall sentence (or a 'No verdict yet' message).

    The best original model per task is the finished original with the highest
    out-of-fold AUROC. A side wins only if the 95% CI of the AUROC difference
    excludes 0; otherwise the task is too close to call. Missing results are
    reported as missing, never filled in.
    """
    improved_dir = Path(improved_dir)
    path = improved_dir / 'comparison.csv'
    if not path.exists():
        return None, f'No verdict yet: the improved stage has not been run (no results in {improved_dir}).'
    rows = pd.read_csv(path)
    choices = outer_fold_choices(improved_dir)
    table = []
    for task in TASKS:
        chosen = choices.get(task, 'not recorded')
        auroc = rows.loc[rows.task.eq(task) & rows.metric.eq('auroc')].dropna(subset=['original_value'])
        if not len(auroc):
            table.append({'task': task, 'new model (outer folds)': chosen,
                          'winner': 'No verdict yet: no finished original model for this task'})
            continue
        best = auroc.sort_values('original_value', ascending=False).iloc[0]
        f1 = rows.loc[rows.task.eq(task) & rows.metric.eq('macro_f1') & rows.original.eq(best.original)].iloc[0]
        entry = {'task': task, 'best original': best.original, 'new model (outer folds)': chosen,
                 'original AUROC': best.original_value,
                 'new AUROC': best.improved_value, 'AUROC new - old (95% CI)': _with_ci(best),
                 'original macro-F1': f1.original_value, 'new macro-F1': f1.improved_value,
                 'macro-F1 new - old (95% CI)': _with_ci(f1)}
        if pd.isna(best.improved_value):
            entry['winner'] = 'No verdict yet: the new model has no AUROC for this task'
        elif pd.isna(best.ci_lower) or pd.isna(best.ci_upper):
            entry['winner'] = 'No verdict yet: no confidence interval for the AUROC difference'
        elif best.ci_lower > 0:
            entry['winner'] = 'New is better'
        elif best.ci_upper < 0:
            entry['winner'] = 'Original is better'
        else:
            ahead = 'new' if best.difference > 0 else 'original' if best.difference < 0 else 'neither'
            entry['winner'] = f'Too close to call ({ahead} slightly ahead)' if ahead != 'neither' else 'Too close to call (tied)'
        table.append(entry)
    frame = pd.DataFrame(table)
    decided = frame.loc[~frame.winner.str.startswith('No verdict')]
    if not len(decided):
        return frame, 'No verdict yet: no task has finished results for both models.'
    new_wins = int(decided.winner.eq('New is better').sum())
    old_wins = int(decided.winner.eq('Original is better').sum())
    close = len(decided) - new_wins - old_wins
    missing = [t for t in frame.loc[frame.winner.str.startswith('No verdict')].task]
    sentence = (f'Overall, the new model won {new_wins} of {len(decided)} tasks and the original won {old_wins}; '
                f'{close} {"was" if close == 1 else "were"} too close to call. Average AUROC: new '
                f'{decided["new AUROC"].mean():.3f}, best original {decided["original AUROC"].mean():.3f}.')
    if missing:
        sentence += f' No verdict yet for: {", ".join(missing)}.'
    return frame, sentence


def _with_ci(row) -> str:
    if pd.isna(row.difference):
        return ''
    ci = f' ({row.ci_lower:+.3f} to {row.ci_upper:+.3f})' if pd.notna(row.ci_lower) and pd.notna(row.ci_upper) else ' (no CI)'
    return f'{row.difference:+.3f}{ci}'


def verdict_section(improved_dir) -> list[str]:
    """Markdown blocks for the top of the research report."""
    frame, sentence = verdict(improved_dir)
    blocks = [VERDICT_TITLE]
    if frame is not None:
        blocks.append(_table(frame))
    blocks += [sentence,
               'A side wins a task only when the 95% paired-bootstrap CI of its AUROC difference excludes 0. '
               '"Best original" is the finished original model with the highest out-of-fold AUROC for that task. '
               '"New model (outer folds)" is what inner CV picked in each outer fold; "clinical data only, no imaging" '
               'means the new result for that task uses no CT information at all. '
               'Section G lists every comparison and the stricter model-to-use rule.']
    return blocks
