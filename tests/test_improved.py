"""Improved stage: tumor measurements, tiling, nested selection, decisions and pipeline integration."""
import copy, hashlib, json, tempfile, unittest
from pathlib import Path
from unittest import mock

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.improved_features import _window, extract_unest_features, pooled_features, tile_origins
from src.improved_models import build, check_inputs, macro_auroc, nested_predictions
from src.improved_run import SECTION_TITLE, decide, report_section, run_improved
from src.tumor_features import FEATURES, resample_pair, tumor_features
from src.updated_data import TASKS, balanced_folds, clinical_labels, label_counts
from src.updated_report import generate_updated_report
from src.updated_train import fit_updated
from tests.synthetic_clinical import write_synthetic_clinical

RADIUS = 15.0


def phantom(spacing, radius=RADIUS, field=90.0):
    """Sphere tumor (80 HU rim, 0 HU core r<8 mm) touching a kidney block, in fat (-100 HU)."""
    spacing = np.asarray(spacing, float)
    n = np.round(field / spacing).astype(int)
    centre = (n - 1) / 2 * spacing
    grid = np.stack(np.meshgrid(*[np.arange(k) * s for k, s in zip(n, spacing)], indexing='ij'), -1) - centre
    r = np.linalg.norm(grid, axis=-1)
    labels = np.zeros(n, np.uint8)
    ct = np.full(n, -100., np.float32)
    kidney = (grid[..., 0] > radius - 6) & (grid[..., 0] < radius + 20) & (np.abs(grid[..., 1]) < 14) \
        & (np.abs(grid[..., 2]) < 22) & (r > radius)
    labels[kidney], ct[kidney] = 1, 150
    labels[r <= radius], ct[r <= radius] = 2, 80
    ct[r <= 8] = 0
    affine = np.diag([*spacing, 1.])
    return nib.Nifti1Image(ct, affine), nib.Nifti1Image(labels, affine)


class FakeEncoder(torch.nn.Module):
    """Stands in for the UNEST encoder: (final, hidden) feature maps derived from intensity."""
    def __init__(self):
        super().__init__()
        self.shapes = []

    def forward(self, x):
        self.shapes.append(tuple(x.shape))
        fine = F.avg_pool3d(x, 4)
        final = F.avg_pool3d(x, 32)
        return torch.cat([final, final ** 2], 1), [None, torch.cat([fine, 1 - fine, fine * 2], 1)]


class TumorFeatureTests(unittest.TestCase):
    def test_sphere_measurements(self):
        f = tumor_features(*phantom((1, 1, 1)))
        true_ml = 4 / 3 * np.pi * RADIUS ** 3 / 1000
        self.assertAlmostEqual(f['volume_ml'], true_ml, delta=.03 * true_ml)
        self.assertAlmostEqual(f['max_diameter_mm'], 2 * RADIUS, delta=1.5)
        self.assertGreater(f['sphericity'], .88)
        self.assertLessEqual(f['sphericity'], 1.0)
        self.assertGreater(f['elongation'], .97)
        self.assertGreater(f['flatness'], .97)
        self.assertAlmostEqual(f['low_hu_fraction'], (8 / RADIUS) ** 3, delta=.03)
        self.assertLess(f['core_minus_rim_hu'], 0)
        self.assertEqual(f['hu_p90'], 80)
        self.assertGreater(f['kidney_contact_mm2'], 50)
        self.assertTrue(0 < f['tumor_kidney_share'] < 1)
        self.assertAlmostEqual(f['perifat_hu_mean'], -100, delta=1)
        self.assertEqual(set(f), set(FEATURES))

    def test_slice_thickness_does_not_change_measurements(self):
        thin, thick = tumor_features(*phantom((1, 1, 1))), tumor_features(*phantom((.8, .8, 5)))
        self.assertAlmostEqual(thick['volume_ml'], thin['volume_ml'], delta=.05 * thin['volume_ml'])
        self.assertAlmostEqual(thick['max_diameter_mm'], thin['max_diameter_mm'], delta=5)
        self.assertAlmostEqual(thick['low_hu_fraction'], thin['low_hu_fraction'], delta=.08)
        self.assertGreater(thick['kidney_contact_mm2'], 0)
        _, labels = resample_pair(*phantom((.8, .8, 5)))
        extent = np.ptp(np.argwhere(labels == 2), axis=0) + 1
        np.testing.assert_allclose(extent, 2 * RADIUS, atol=6)  # measured on the 1 mm grid, not in slices


class TilingTests(unittest.TestCase):
    def test_tiles_cover_region_without_resizing(self):
        rng = np.random.default_rng(0)
        for size in [(10, 12, 8), (95, 40, 30), (97, 97, 97), (200, 150, 120)]:
            shape = tuple(s + 60 for s in size)
            region = np.zeros(shape, bool)
            start = rng.integers(0, 60, 3)
            region[tuple(slice(a, a + s) for a, s in zip(start, size))] = True
            covered = np.zeros(shape, bool)
            origins = tile_origins(region, 96, 64)
            for origin in origins:
                self.assertEqual(_window(region, origin, 96, False).shape, (96, 96, 96))
                covered[tuple(slice(max(o, 0), max(o + 96, 0)) for o in origin)] = True
            self.assertTrue(covered[region].all(), size)
            expected = int(np.prod([1 if s <= 96 else int(np.ceil((s - 96) / 64)) + 1 for s in size]))
            self.assertEqual(len(origins), expected)

    def test_large_tumor_uses_several_full_resolution_tiles(self):
        ct, mask = phantom((1, 1, 1), radius=60, field=170)
        image, labels = resample_pair(ct, mask, {'crop_margin_mm': 40})
        encoder = FakeEncoder()
        vector = pooled_features(encoder, image, labels, [-175, 250], {'stride': 64})
        self.assertGreater(len(encoder.shapes), 1)
        self.assertTrue(all(s == (1, 1, 96, 96, 96) for s in encoder.shapes))
        self.assertEqual(vector.shape, (2 * (3 + 2),))
        self.assertTrue(np.isfinite(vector).all())
        tumor_fine, around_fine = vector[:3], vector[5:8]
        self.assertGreater(tumor_fine[0], around_fine[0])  # tumor (80 HU) brighter than fat around it

    def test_cache_and_failing_patient_is_named(self):
        records = pd.DataFrame({'patient_id': ['KiTS-00001', 'KiTS-00002'], 'arterial_path': ['a', 'b'],
                                'segmentation_path': ['a', 'b']})
        calls = []
        def loader(ct_path, mask_path):
            calls.append(ct_path)
            return phantom((1, 1, 1))
        original = {'preprocessing': {'hu_clip': [-175, 250], 'tumor_label': 2}}
        with tempfile.TemporaryDirectory() as tmp:
            ids, first = extract_unest_features(records, {}, original, Path(tmp), FakeEncoder(), loader, 'test')
            self.assertEqual(ids, records.patient_id.tolist())
            _, second = extract_unest_features(records, {}, original, Path(tmp), FakeEncoder(), loader, 'test')
            np.testing.assert_array_equal(first, second)
            self.assertEqual(len(calls), 2)  # second call read the cache
            def broken(ct_path, mask_path):
                raise OSError('unreadable scan')
            with self.assertRaisesRegex(RuntimeError, 'KiTS-00003'):
                extract_unest_features(pd.DataFrame({'patient_id': ['KiTS-00003'], 'arterial_path': ['c'],
                                                     'segmentation_path': ['c']}), {}, original, Path(tmp),
                                       FakeEncoder(), broken, 'test')


def model_frame(n=120, seed=0, signal=None):
    """Synthetic patient table with clinical columns, tf_/unest_ features, labels and 5 folds."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({'patient_id': [f'KiTS-{i:05d}' for i in range(n)],
                          'age_at_nephrectomy': rng.normal(60, 10, n), 'body_mass_index': rng.normal(29, 5, n),
                          'radiographic_size': rng.uniform(2, 10, n), 'gender': rng.choice(['male', 'female'], n),
                          'smoking_history': rng.choice(['never_smoked', 'current_smoker'], n),
                          'fold': np.arange(n) % 5})
    for name in ['low_hu_fraction', 'volume_ml', 'sphericity']:
        frame[f'tf_{name}'] = rng.normal(size=n)
    for i in range(30):
        frame[f'unest_{i}'] = rng.normal(size=n)
    frame['subtype'] = rng.integers(0, 3, n)
    frame['grade'] = rng.integers(0, 2, n)
    frame['stage'] = rng.integers(0, 2, n)
    frame['necrosis'] = rng.integers(0, 2, n)
    if signal:
        frame['necrosis'] = (frame[signal] + .3 * rng.normal(size=n) > 0).astype(int)
    frame.loc[frame.index[:6], 'grade'] = -1
    return frame


class ModelTests(unittest.TestCase):
    config = {'inner_folds': 3, 'inner_repeats': 2}

    def test_planted_signal_is_found(self):
        for signal, marker in [('tf_low_hu_fraction', 'tumor'), ('unest_3', 'unest')]:
            frame = model_frame(signal=signal)
            p, log = nested_predictions(frame, self.config, 1, tasks=['necrosis'])
            self.assertTrue(log.chosen.str.contains(marker).all(), log.chosen.tolist())
            self.assertGreater(macro_auroc(frame.necrosis.to_numpy(), p['necrosis']), .85)

    def test_clinical_kept_without_enough_gain(self):
        frame = model_frame(seed=3)
        _, log = nested_predictions(frame, {**self.config, 'min_auroc_gain': 1.0}, 1, tasks=['stage'])
        self.assertTrue(log.chosen.eq('clinical').all())

    def test_outer_test_labels_never_used(self):
        frame = model_frame(signal='tf_low_hu_fraction')
        first, _ = nested_predictions(frame, self.config, 1)
        scrambled = frame.copy()
        test = scrambled.fold.eq(0)
        for task in TASKS:
            scrambled.loc[test, task] = np.random.default_rng(9).permutation(scrambled.loc[test, task].to_numpy())
        second, _ = nested_predictions(scrambled, self.config, 1)
        for task in TASKS:
            np.testing.assert_array_equal(first[task][test.to_numpy()], second[task][test.to_numpy()])

    def test_transforms_fit_on_training_rows_only(self):
        frame = model_frame()
        train, test = frame[frame.fold != 0].copy(), frame[frame.fold == 0].copy()
        train.loc[train.index[0], 'tf_volume_ml'] = np.nan
        test['tf_volume_ml'] = 1e6
        pipe, columns = build('clinical_tumor', train, len(train), {})
        pipe.fit(train[columns], train.necrosis)
        tumor = pipe.named_steps['prep'].named_transformers_['tumor']
        index = [c for c in columns if c.startswith('tf_')].index('tf_volume_ml')
        self.assertAlmostEqual(tumor.named_steps['impute'].statistics_[index], np.nanmedian(train.tf_volume_ml))
        pca, columns = build('unest_pca', train, len(train), {})
        pca.fit(train[columns], train.necrosis)
        np.testing.assert_allclose(pca.named_steps['prep'].named_steps['scale'].mean_, train[columns].mean().to_numpy())
        self.assertEqual(pca.named_steps['prep'].named_steps['pca'].n_components_, 20)

    def test_forbidden_inputs_refused(self):
        for column in ['pathologic_size', 'malignant', 'ischemia_time', 'necrosis', 'tumor_isup_grade']:
            with self.assertRaises(ValueError):
                check_inputs(['age_at_nephrectomy', column])
        frame = model_frame()
        frame['tumor_necrosis'] = 'True'  # a target column with a tumor_ prefix is not a tumor feature
        _, columns = build('clinical_tumor', frame, len(frame), {})
        self.assertNotIn('tumor_necrosis', columns)
        self.assertNotIn('pathologic_size', columns)


def comparison_rows(drop):
    rows = []
    for task in TASKS:
        for metric in ['auroc', 'macro_f1', 'balanced_accuracy']:
            difference = drop if (task, metric) == ('grade', 'macro_f1') else .03
            rows.append({'task': task, 'metric': metric, 'original': 'unest_frozen', 'difference': difference})
    return pd.DataFrame(rows)


class DecisionTests(unittest.TestCase):
    def test_original_kept_when_any_metric_drops(self):
        decisions = decide(comparison_rows(-.02), .01)
        self.assertEqual(decisions['grade']['decision'], 'keep original')
        self.assertIn('macro_f1', decisions['grade']['reason'])
        self.assertEqual(decisions['stage']['decision'], 'use improved')
        self.assertEqual(decide(comparison_rows(-.005), .01)['grade']['decision'], 'use improved')
        self.assertEqual(decide(pd.DataFrame(columns=['task', 'metric', 'original', 'difference']), .01)['stage']['decision'],
                         'keep original')


def tree_digest(root: Path, skip=()) -> dict:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*')) if p.is_file() and not any(s in p.parts for s in skip)}


def run_script(module, argv):
    """Call scripts.train_updated.main, then remove the log handlers it added to the root logger."""
    import logging
    root = logging.getLogger()
    existing = list(root.handlers)
    try:
        module.main(argv)
    finally:
        for handler in [h for h in root.handlers if h not in existing]:
            handler.close()
            root.removeHandler(handler)


class PipelineIntegrationTests(unittest.TestCase):
    """A small synthetic original run trained with her fit_updated, then the improved stage."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        config = json.loads(Path('configs/updated_four_task.yaml').read_text())
        config.update(output_dir=str(root / 'original'), run_id='synthetic_run', models=['unest_frozen'],
                      variants=['primary'], clinical_path=write_synthetic_clinical(root / 'clinical.csv'))
        config['training'].update(folds=3, epochs=2, patience=2, bootstrap_samples=20)
        cls.config = config
        data = clinical_labels(config)
        records = data.query('subtype >= 0').sort_values('patient_id').reset_index(drop=True)
        records['fold'] = balanced_folds(records, 3, config['seed'])
        out = Path(config['output_dir'])
        out.mkdir(parents=True)
        records.to_csv(out / 'dataset_manifest.csv', index=False)
        records.to_csv(out / 'splits.csv', index=False)
        (out / 'dataset_summary.json').write_text(json.dumps({
            'starting_patients': len(data), 'subtype_selected_patients': len(records), 'modeling_patients': len(records),
            'excluded_patients': len(data) - len(records), 'final_label_counts': label_counts(records)}))
        cls.records = records
        cls.features = np.random.default_rng(3).normal(size=(len(records), 4, 2, 1920)).astype(np.float32)
        cls.run_dir = out / 'runs' / 'synthetic_run'
        cls.run_dir.mkdir(parents=True)
        (cls.run_dir / 'config.json').write_text(json.dumps(config))
        for backbone in ['unest_frozen', 'clinical_only']:
            for fold in range(3):
                fit_updated(records, cls.features, config, cls.run_dir, backbone, 'primary', TASKS, fold)
        rng = np.random.default_rng(5)
        cls.tumor = pd.DataFrame({'patient_id': records.patient_id, **{f: rng.normal(size=len(records)) for f in FEATURES}})
        cls.improved = {'original_config': 'unused', 'output_dir': str(root / 'improved_01'), 'seed': 2026,
                        'models': {'inner_folds': 3, 'inner_repeats': 2},
                        'comparison': {'compare_with': ['unest_frozen', 'resnet18', 'clinical_only'],
                                       'max_metric_drop': .01, 'bootstrap_samples': 20}}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_improved_stage_leaves_original_results_identical(self):
        before = tree_digest(Path(self.config['output_dir']))
        unest = (self.records.patient_id.tolist(), np.random.default_rng(1).normal(size=(len(self.records), 40)))
        decisions = run_improved(self.improved, self.config, tumor_table=self.tumor, unest=unest)
        self.assertEqual(before, tree_digest(Path(self.config['output_dir'])))
        self.assertEqual(set(decisions), set(TASKS))
        out = Path(self.improved['output_dir'])
        comparison = pd.read_csv(out / 'comparison.csv')
        self.assertEqual(set(comparison.original), {'unest_frozen', 'clinical_only'})  # resnet18 not finished
        self.assertTrue(comparison.ci_lower.notna().any())
        # Retraining her models after the improved stage reproduces her predictions exactly.
        with tempfile.TemporaryDirectory() as again:
            for backbone in ['unest_frozen', 'clinical_only']:
                for fold in range(3):
                    fit_updated(self.records, self.features, self.config, Path(again), backbone, 'primary', TASKS, fold)
                    name = f'{backbone}/primary/multitask/fold_{fold}/test'
                    for file in ['predictions.json', 'metrics.json']:
                        self.assertEqual((self.run_dir / name / file).read_bytes(), (Path(again) / name / file).read_bytes())

    def test_improved_output_must_be_separate(self):
        bad = {**self.improved, 'output_dir': self.config['output_dir']}
        with self.assertRaisesRegex(ValueError, 'separate'):
            run_improved(bad, self.config, no_unest=True, tumor_table=self.tumor)

    def test_report_section_before_and_after_improved_stage(self):
        missing = Path(self.tmp.name) / 'not_run'
        generate_updated_report(self.config, self.run_dir, improved_dir=missing)
        report = (self.run_dir / 'research_report.md').read_text()
        self.assertIn(SECTION_TITLE, report)
        self.assertIn('has not been run', report)
        headings = ['## A.', '## B.', '## C.', '## D.', '## E.', '## F.', SECTION_TITLE, '## Reproduction']
        self.assertEqual([report.index(h) for h in headings], sorted(report.index(h) for h in headings))
        out = Path(self.tmp.name) / 'improved_report'
        run_improved({**self.improved, 'output_dir': str(out)}, self.config, no_unest=True, tumor_table=self.tumor)
        generate_updated_report(self.config, self.run_dir, improved_dir=out)
        report = (self.run_dir / 'research_report.md').read_text()
        self.assertNotIn('has not been run', report)
        self.assertIn('model to use', report)
        self.assertIn('95% CI', report)
        self.assertIn('UNEST not used', report)
        decisions = json.loads((out / 'decisions.json').read_text())['decisions']
        for task, decision in decisions.items():
            self.assertIn(f'| {task} | {decision["decision"]} |', report)
        self.assertEqual(report_section(out)[0], SECTION_TITLE)

    def test_train_script_options(self):
        from scripts import train_updated
        config_path = Path(self.tmp.name) / 'options.yaml'
        config_path.write_text(json.dumps({**self.config, 'output_dir': str(Path(self.tmp.name) / 'options_out')}))
        cases = {(): (1, 1), ('--skip-improved',): (1, 0), ('--improved-only',): (0, 1)}
        for flags, (suite_calls, stage_calls) in cases.items():
            with mock.patch.object(train_updated, 'execute_suite') as suite, \
                    mock.patch('src.improved_run.run_improved_stage') as stage:
                run_script(train_updated, ['--config', str(config_path), *flags])
                self.assertEqual((suite.call_count, stage.call_count), (suite_calls, stage_calls), flags)
                if suite_calls:
                    self.assertFalse(suite.call_args.args[1])  # resume flag passed through unchanged
                if stage_calls:
                    self.assertEqual(stage.call_args.args[1], 'configs/improved.yaml')
        with mock.patch.object(train_updated, 'execute_suite'), mock.patch('src.improved_run.run_improved_stage') as stage:
            run_script(train_updated, ['--config', str(config_path), '--improved-only', '--no-unest'])
            self.assertTrue(stage.call_args.kwargs['no_unest'])
        with self.assertRaises(SystemExit):
            run_script(train_updated, ['--config', str(config_path), '--improved-only', '--skip-improved'])

    def test_improved_only_end_to_end_without_unest(self):
        from scripts import train_updated
        out = Path(self.tmp.name) / 'e2e_improved'
        out.mkdir()
        self.tumor.to_csv(out / 'tumor_features.csv', index=False)  # stands in for features from scans
        improved_path = Path(self.tmp.name) / 'improved.yaml'
        improved_path.write_text(json.dumps({**self.improved, 'output_dir': str(out)}))
        config_path = Path(self.tmp.name) / 'e2e.yaml'
        config_path.write_text(json.dumps(self.config))
        before = tree_digest(self.run_dir, skip=('evaluation',))
        with mock.patch.object(train_updated, 'execute_suite') as suite:
            run_script(train_updated, ['--config', str(config_path), '--improved-only', '--no-unest',
                                '--improved-config', str(improved_path)])
        suite.assert_not_called()
        self.assertTrue((out / 'decisions.json').exists())
        report = (self.run_dir / 'research_report.md').read_text()
        self.assertIn('model to use', report)
        after = tree_digest(self.run_dir, skip=('evaluation',))
        model_files = [k for k in before if '/fold_' in k]
        self.assertTrue(model_files)
        self.assertEqual({k: before[k] for k in model_files}, {k: after[k] for k in model_files})


if __name__ == '__main__':
    unittest.main()
