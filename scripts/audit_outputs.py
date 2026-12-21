"""Verify saved experiment outputs without retraining or changing model predictions."""
import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.clinical_features import TARGETS, read_clinical, make_transformer
from src.comparison import aggregate
from src.metrics import classification_metrics, scalar_metrics
from src.splits import LABELS
from src.utils import fingerprint, write_json


def audit_outputs(root: Path, output: Path) -> dict:
    """Check fold partitions, labels, checkpoint selection, transforms and saved metrics."""
    configuration = json.loads((root / 'multitask/fold_0/config.json').read_text())
    folds = configuration['training']['folds']
    clinical = read_clinical(configuration['clinical_path']).set_index('patient_id')
    expected = pd.read_csv(Path(configuration['output_dir']) / 'splits.csv', dtype={c: str for c in LABELS})
    expected = expected.set_index('patient_id')
    split_hash = fingerprint(Path(configuration['output_dir']) / 'splits.csv')
    rows, prediction_counts, baseline_rows = [], {}, []
    aggregate_data = {}
    for model_name in ['multitask', *TARGETS]:
        tasks = TARGETS if model_name == 'multitask' else [model_name]
        for fold in range(folds):
            directory = root / model_name / f'fold_{fold}'
            for name in ['completion.json', 'best_model.pt', 'last_model.pt', 'splits.csv',
                         'training_metrics.csv', 'training.log', 'architecture.json', 'class_weights.json',
                         'environment.json', 'config.json', 'test/metrics.json', 'test/predictions.json']:
                assert (directory / name).is_file(), f'Missing {directory / name}'
            config = json.loads((directory / 'config.json').read_text())
            assert config == configuration, f'Config mismatch: {directory}'
            completion = json.loads((directory / 'completion.json').read_text())
            assert completion['completed'] and completion['outer_test_fold'] == fold
            split = pd.read_csv(directory / 'splits.csv', dtype={c: str for c in LABELS})
            assert split.patient_id.is_unique and set(split.patient_id) == set(expected.index)
            for part, expected_folds in [('test', [fold]), ('validation', [(fold+1) % folds]),
                                         ('train', [f for f in range(folds) if f not in [fold, (fold+1) % folds]])]:
                assert set(split.loc[split.partition == part, 'patient_id']) == set(expected.index[expected.fold.isin(expected_folds)])
            for column in ['fold', *LABELS]:
                assert split.set_index('patient_id')[column].sort_index().equals(expected[column].sort_index()), f'{column} mismatch: {directory}'
            train_ids = split.loc[split.partition == 'train', 'patient_id']
            fresh = make_transformer().fit(clinical.loc[train_ids])
            history = pd.read_csv(directory / 'training_metrics.csv')
            assert history.epoch.is_unique and np.isfinite(history.total_loss).all()
            best_index = history.validation_macro_f1.idxmax()
            best_score = float(history.loc[best_index, 'validation_macro_f1'])
            best_epoch = int(history.loc[best_index, 'epoch'])
            for name, epoch in [('best_model.pt', best_epoch), ('last_model.pt', int(history.epoch.iloc[-1]))]:
                checkpoint = torch.load(directory / name, map_location='cpu', weights_only=False)
                assert checkpoint['fold'] == fold and checkpoint['tasks'] == tasks
                assert checkpoint['config'] == config and checkpoint['split_sha256'] == split_hash
                assert checkpoint['epoch'] == epoch
                assert np.isclose(checkpoint['best_score'], best_score)
                for transform in ['impute', 'scale']:
                    statistic = 'statistics_' if transform == 'impute' else 'mean_'
                    saved = checkpoint['clinical_transformer'].named_transformers_['numeric'].named_steps[transform]
                    current = fresh.named_transformers_['numeric'].named_steps[transform]
                    np.testing.assert_allclose(getattr(saved, statistic), getattr(current, statistic))
                np.testing.assert_allclose(checkpoint['clinical_transformer'].transform(clinical.loc[split.patient_id]),
                                           fresh.transform(clinical.loc[split.patient_id]))
                expected_weights = {}
                for task, column in zip(TARGETS, LABELS):
                    counts = np.array([(split.loc[split.partition == 'train', column] == label).sum()
                                       for label in checkpoint['classes'][task]], dtype=float)
                    weights = np.ones(len(counts)); present = counts > 0
                    weights[present] = counts.sum() / (present.sum() * counts[present])
                    expected_weights[task] = weights
                recorded_weights = json.loads((directory / 'class_weights.json').read_text())
                for task in TARGETS:
                    np.testing.assert_allclose(recorded_weights[task], expected_weights[task], rtol=1e-6)
                del checkpoint
            saved = json.loads((directory / 'test/predictions.json').read_text())
            saved_metrics = json.loads((directory / 'test/metrics.json').read_text())
            labels = np.asarray(saved['labels'])
            for task, column in zip(TARGETS, LABELS):
                decoded = [saved['classes'][task][v] for v in labels[:, TARGETS.index(task)]]
                assert decoded == expected.loc[saved['patient_ids'], column].tolist(), f'Label mismatch: {directory}'
                assert decoded == clinical.loc[saved['patient_ids'], task].tolist(), f'Clinical label mismatch: {directory}'
            for task in tasks:
                probability = np.asarray(saved['probabilities'][task])
                result = classification_metrics(labels[:, TARGETS.index(task)], probability, saved['classes'][task])
                for metric in ['accuracy', 'balanced_accuracy', 'macro_f1', 'weighted_f1', 'auroc', 'auprc']:
                    if result[metric] is not None:
                        assert np.isclose(saved_metrics[task][metric], result[metric]), f'Metric mismatch: {directory} {metric}'
                for figure in ['curves.png', 'confusion_matrix.png']:
                    assert (directory / 'test' / task / figure).exists()
            rows.append({'model': model_name, 'fold': fold, 'epochs': len(history), 'best_epoch': best_epoch,
                         'best_validation_macro_f1': best_score, 'test_n': len(saved['patient_ids']),
                         'final_training_loss': float(history.total_loss.iloc[-1])})
        for task in tasks:
            aggregate_data[(model_name, task)] = aggregate(root / model_name, task, folds)
            ids, y, probability, classes, signature = aggregate_data[(model_name, task)]
            prediction_counts[f'{model_name}/{task}'] = dict(Counter(classes[task][i] for i in probability.argmax(1)))
    comparison = pd.read_csv(root / 'comparison/model_comparison.csv')
    assert len(comparison) == 18 and not comparison.duplicated(['task', 'metric']).any()
    auroc_rows = []
    for task in TARGETS:
        joint, separate = aggregate_data[('multitask', task)], aggregate_data[(task, task)]
        assert joint[0] == separate[0] and joint[3:] == separate[3:]
        np.testing.assert_array_equal(joint[1], separate[1])
        ids, labels, probabilities, classes, _ = joint
        actual = labels[:, TARGETS.index(task)]
        first, second = scalar_metrics(actual, probabilities), scalar_metrics(actual, separate[2])
        for _, row in comparison.loc[comparison.task == task].iterrows():
            assert row.n == len(ids) == len(expected)
            assert np.isclose(row.multitask, first[row.metric]) and np.isclose(row.single_task, second[row.metric])
            assert np.isclose(row.difference, row.multitask-row.single_task)
            assert row.ci_lower <= row.ci_upper and 0 < row.valid_bootstraps <= configuration['training']['bootstrap_samples']
        for variant in ['multitask', 'single_task']:
            location = root / 'comparison' / variant / task
            for name in ['metrics.json', 'predictions.json', f'{task}/curves.png', f'{task}/confusion_matrix.png']:
                assert (location / name).is_file(), f'Missing aggregate artifact {location/name}'
        auroc_rows.append(comparison.loc[(comparison.task == task) & (comparison.metric == 'auroc')].iloc[0].to_dict())
        # Classify using each fold's training majority only; no test-set majority is used.
        predictions = []
        for pid in ids:
            fold = int(expected.loc[pid, 'fold'])
            training = expected.loc[~expected.fold.isin([fold, (fold+1) % folds])]
            column = LABELS[TARGETS.index(task)]
            majority = training[column].value_counts().idxmax()
            predictions.append(classes[task].index(majority))
        baseline = np.eye(len(classes[task]))[predictions]
        baseline_rows.append(dict(task=task, method='outer-fold training-majority classifier', **scalar_metrics(actual, baseline)))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / 'training_run_audit.csv', index=False)
    pd.DataFrame(baseline_rows).to_csv(output / 'majority_baselines.csv', index=False)
    subtype_counts=prediction_counts[f'{TARGETS[1]}/{TARGETS[1]}']
    subtype_bootstraps=int(comparison.loc[(comparison.task==TARGETS[1]) & (comparison.metric=='auroc'),'valid_bootstraps'].iloc[0])
    limitations=['No checkpoint-to-prediction replay; saved outputs and metadata validated.',
                 f'Histology macro AUROC interval retains {subtype_bootstraps}/{configuration["training"]["bootstrap_samples"]} bootstrap samples.',
                 'Internal validation only; full-model fitting uncertainty is not captured by the bootstrap.']
    if len(subtype_counts)==1:
        label=next(iter(subtype_counts))
        limitations.append(f'Histology single-task classifier predicts {label} for every OOF patient.')
    audit = {'audited_at_utc': datetime.now(timezone.utc).isoformat(), 'run_directory': str(root),
             'completed_fold_runs': len(rows), 'expected_fold_runs': folds*4, 'unique_oof_patients_per_model': len(expected),
             'integrity_checks_passed': True, 'checks': ['all expected artifacts', 'identical disjoint patient partitions',
             'labels match clinical table', 'training-only clinical transformer statistics', 'training-only class weights',
             'best/last checkpoint selection', 'finite normalized probabilities', 'recomputed point estimates',
             'single OOF prediction per patient', 'matched comparison configuration'],
             'bootstrap_intervals': 'Saved bounds/counts checked; resampling was not rerun in this audit.',
             'prediction_counts': prediction_counts, 'auroc_comparison': auroc_rows,
             'optional_outputs_missing': {'ablations': not any(p.name != root.name for p in root.parent.iterdir() if p.is_dir()),
                                           'explainability': not (Path(configuration['output_dir'])/'explainability').exists()},
             'limitations': limitations}
    write_json(output / 'output_audit.json', audit)
    return audit

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, default=Path('outputs/runs/renal_main_01'))
    parser.add_argument('--output', type=Path, default=Path('outputs/audit'))
    args = parser.parse_args()
    result = audit_outputs(args.run_root, args.output)
    print(json.dumps(result, indent=2))
