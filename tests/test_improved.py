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
from src.improved_models import (build, check_inputs, choose, coefficients, final_model, inner_scores, macro_auroc,
                                  nested_predictions, predict_members)
from src.improved_run import FINAL_MODELS, SECTION_TITLE, VERDICT_TITLE, decide, report_section, run_improved, verdict
from src.tumor_features import FEATURES, resample_pair, tumor_features
from src.updated_data import TASKS, balanced_folds, clinical_labels, label_counts
from src.updated_report import generate_updated_report
from src.updated_train import fit_updated
from tests.synthetic_clinical import write_synthetic_clinical

RADIUS = 15.0


def phantom(spacing, radius=RADIUS, field=90.0, noise=0.0, offset=(0, 0, 0)):
    """Sphere tumor (80 HU rim, 0 HU core r<8 mm) touching a kidney block, in fat (-100 HU)."""
    spacing = np.asarray(spacing, float)
    n = np.round(field / spacing).astype(int)
    centre = (n - 1) / 2 * spacing + np.asarray(offset, float)
    grid = np.stack(np.meshgrid(*[np.arange(k) * s for k, s in zip(n, spacing)], indexing='ij'), -1) - centre
    r = np.linalg.norm(grid, axis=-1)
    labels = np.zeros(n, np.uint8)
    ct = np.full(n, -100., np.float32)
    kidney = (grid[..., 0] > radius - 6) & (grid[..., 0] < radius + 20) & (np.abs(grid[..., 1]) < 14) \
        & (np.abs(grid[..., 2]) < 22) & (r > radius)
    labels[kidney], ct[kidney] = 1, 150
    labels[r <= radius], ct[r <= radius] = 2, 80
    ct[r <= 8] = 0
    if noise:
        ct += np.random.default_rng(0).normal(0, noise, ct.shape).astype(np.float32)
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


def comparison_rows(drop, auroc_new=.80, originals=(('unest_frozen', .75),)):
    """Comparison rows: AUROC old/new per original; grade macro-F1 changes by `drop`, others by +0.03."""
    rows = []
    for task in TASKS:
        for original, old_auroc in originals:
            for metric in ['auroc', 'macro_f1', 'balanced_accuracy']:
                if metric == 'auroc':
                    old, new = old_auroc, auroc_new
                else:
                    old, new = .60, .60 + (drop if (task, metric) == ('grade', 'macro_f1') else .03)
                rows.append({'task': task, 'metric': metric, 'original': original, 'original_value': old,
                             'improved_value': new, 'difference': new - old})
    return pd.DataFrame(rows)


class DecisionTests(unittest.TestCase):
    def test_original_kept_when_any_metric_drops(self):
        decisions = decide(comparison_rows(-.02), .01)
        self.assertEqual(decisions['grade']['decision'], 'keep original')
        self.assertIn('macro_f1', decisions['grade']['reason'])
        self.assertEqual(decisions['stage']['decision'], 'use improved')
        self.assertEqual(decide(comparison_rows(-.005), .01)['grade']['decision'], 'use improved')
        self.assertEqual(decide(pd.DataFrame(columns=['task', 'metric', 'original', 'original_value', 'improved_value',
                                                      'difference']), .01)['stage']['decision'], 'keep original')

    def test_use_improved_needs_higher_auroc_than_best_original(self):
        # No metric drops more than 0.01, but AUROC is 0.005 below the original: keep original.
        decisions = decide(comparison_rows(0, auroc_new=.745), .01)
        self.assertTrue(all(d['decision'] == 'keep original' for d in decisions.values()))
        self.assertIn('not higher than the best original', decisions['stage']['reason'])
        # Equal AUROC is not higher either.
        self.assertEqual(decide(comparison_rows(0, auroc_new=.75), .01)['stage']['decision'], 'keep original')
        # Beats one original but not the best one (resnet18 at 0.79).
        two = comparison_rows(0, auroc_new=.785, originals=(('unest_frozen', .75), ('resnet18', .79)))
        decision = decide(two, .01)['stage']
        self.assertEqual(decision['decision'], 'keep original')
        self.assertIn('resnet18', decision['reason'])
        better = decide(comparison_rows(0, auroc_new=.80, originals=(('unest_frozen', .75), ('resnet18', .79))), .01)
        self.assertEqual(better['stage']['decision'], 'use improved')
        self.assertIn('resnet18 0.790', better['stage']['reason'])


class SettingsTests(unittest.TestCase):
    def test_fixed_regularisation_and_whitened_pca(self):
        from src.improved_models import DEFAULTS
        self.assertEqual(DEFAULTS['C'], 0.1)
        self.assertEqual(json.loads(Path('configs/improved.yaml').read_text())['models']['C'], 0.1)
        frame = model_frame()
        pipe, columns = build('unest_pca', frame, len(frame), {})
        model = pipe.named_steps['model']
        if 'alpha' in model.get_params():
            self.assertAlmostEqual(model.get_params()['alpha'], 10.0)  # scikit-learn >= 1.10: alpha = 1/C
        else:
            self.assertAlmostEqual(model.get_params()['C'], 0.1)
        self.assertTrue(pipe.named_steps['prep'].named_steps['pca'].whiten)
        transformed = pipe.named_steps['prep'].fit_transform(frame[columns])
        np.testing.assert_allclose(transformed.std(axis=0, ddof=1), 1, atol=1e-6)  # whitened components

    def test_report_blank_cells_without_fillna_warning(self):
        import warnings
        from src.updated_report import blank_missing, markdown_table
        counts = {'subtype': {'valid': 183, 'masked': 0, 'classes': {'clear_cell_rcc': 143, 'papillary': 21, 'chromophobe': 19}},
                  'grade': {'valid': 164, 'masked': 19, 'classes': {'low_1_2': 113, 'high_3_4': 51}},
                  'necrosis': {'valid': 178, 'masked': 5, 'classes': {'absent': 137, 'present': 41}},
                  'stage': {'valid': 183, 'masked': 0, 'classes': {'pT1_pT2': 138, 'pT3_pT4': 45}}}
        frame = pd.DataFrame([dict(task=t, valid=v['valid'], masked=v['masked'], **v['classes']) for t, v in counts.items()])
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            table = markdown_table(blank_missing(frame))
        # Exactly what the previous fillna('') version produced.
        expected = ('| task | valid | masked | clear_cell_rcc | papillary | chromophobe | low_1_2 | high_3_4 | absent | present | pT1_pT2 | pT3_pT4 |\n'
                    '|---|---|---|---|---|---|---|---|---|---|---|---|\n'
                    '| subtype | 183 | 0 | 143.0000 | 21.0000 | 19.0000 |  |  |  |  |  |  |\n'
                    '| grade | 164 | 19 |  |  |  | 113.0000 | 51.0000 |  |  |  |  |\n'
                    '| necrosis | 178 | 5 |  |  |  |  |  | 137.0000 | 41.0000 |  |  |\n'
                    '| stage | 183 | 0 |  |  |  |  |  |  |  | 138.0000 | 45.0000 |')
        self.assertEqual(table, expected)


class TumorCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        rows = []
        for number, radius in [(1, 12.0), (2, 15.0)]:
            ct, mask = phantom((1, 1, 2), radius=radius)
            ct_path, mask_path = root / f'ct{number}.nii.gz', root / f'mask{number}.nii.gz'
            nib.save(ct, ct_path)
            nib.save(mask, mask_path)
            rows.append({'patient_id': f'KiTS-{number:05d}', 'arterial_path': str(ct_path), 'segmentation_path': str(mask_path)})
        self.records = pd.DataFrame(rows)
        self.out = root / 'improved'
        self.out.mkdir()
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def loader(self, ct_path, mask_path):
        self.calls.append(ct_path)
        return nib.load(ct_path), nib.load(mask_path)

    def cached(self, records=None, settings=None):
        from src.improved_run import cached_tumor_table
        self.calls.clear()
        table, reused = cached_tumor_table(self.records if records is None else records,
                                           settings or {'tumor_label': 2}, self.out, self.loader)
        return table, reused

    def test_reused_only_when_inputs_unchanged(self):
        import os
        first, reused = self.cached()
        self.assertFalse(reused)
        self.assertEqual(len(self.calls), 2)
        again, reused = self.cached()
        self.assertTrue(reused)
        self.assertEqual(self.calls, [])
        pd.testing.assert_frame_equal(first, again)
        _, reused = self.cached(settings={'tumor_label': 2, 'low_hu_threshold': 20})  # settings changed
        self.assertFalse(reused)
        _, reused = self.cached()  # back to the original settings: recomputed, then cached again
        self.assertFalse(reused)
        self.assertTrue(self.cached()[1])
        path = Path(self.records.arterial_path[0])
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10 ** 9))  # scan file changed
        self.assertFalse(self.cached()[1])
        self.assertTrue(self.cached()[1])
        self.assertFalse(self.cached(records=self.records.head(1))[1])  # patients changed
        self.assertFalse(self.cached()[1])
        with mock.patch('src.improved_run.fingerprint', return_value='different-code'):
            self.assertFalse(self.cached()[1])  # tumor_features.py changed

    def test_existing_csv_without_provenance_is_recalculated(self):
        pd.DataFrame({'patient_id': self.records.patient_id, **{f: 0.0 for f in FEATURES}}).to_csv(
            self.out / 'tumor_features.csv', index=False)
        table, reused = self.cached()
        self.assertFalse(reused)
        self.assertGreater(table.volume_ml.min(), 1)  # real measurements replaced the stale zeros


class OuterFoldChoiceTests(unittest.TestCase):
    def test_verdict_names_outer_fold_models_and_flags_clinical_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_comparison(Path(tmp), [{'task': t, 'original': 'unest_frozen', 'original_value': .7,
                                          'improved_value': .72, 'difference': .02, 'ci_lower': -.03, 'ci_upper': .07}
                                         for t in ['subtype', 'grade', 'necrosis']])
            chosen = {'subtype': ['clinical'] * 5, 'grade': ['clinical_tumor'] * 3 + ['clinical'] * 2,
                      'necrosis': ['avg_all'] * 5}
            pd.DataFrame([{'task': t, 'fold': f, 'chosen': c} for t, names in chosen.items()
                          for f, c in enumerate(names)]).to_csv(Path(tmp) / 'model_selection.csv', index=False)
            frame, _ = verdict(tmp)
        column = frame.set_index('task')['new model (outer folds)']
        self.assertEqual(column['subtype'], 'clinical data only, no imaging (all 5 folds)')
        self.assertEqual(column['grade'], 'clinical + tumor measurements 3/5; clinical data only (no imaging) 2/5')
        self.assertEqual(column['necrosis'], 'average of clinical, clinical + tumor and UNEST 5/5')
        self.assertEqual(column['stage'], 'not recorded')


class ImportanceAndFinalModelTests(unittest.TestCase):
    config = {'inner_folds': 3, 'inner_repeats': 2}

    def test_planted_tumor_measurement_has_largest_weight(self):
        frame = model_frame(signal='tf_low_hu_fraction')
        table = coefficients(frame, 'necrosis', self.config)
        top = table.sort_values('abs_mean', ascending=False).iloc[0]
        self.assertEqual(top.feature, 'tf_low_hu_fraction')
        self.assertGreater(top.mean_weight, 0)  # more low-HU tissue -> necrosis present
        self.assertEqual(top.folds, 5)
        self.assertEqual(top.kind, 'tumor')
        self.assertIn('age_at_nephrectomy', set(table.feature))
        subtype = coefficients(frame, 'subtype', self.config)
        self.assertEqual(set(subtype['class']), {'clear_cell_rcc', 'papillary', 'chromophobe'})

    def test_final_model_chosen_by_cv_without_outer_folds(self):
        frame = model_frame(signal='tf_low_hu_fraction')
        model = final_model(frame, 'necrosis', self.config, seed=4)
        expected = choose(inner_scores(frame, frame.necrosis.to_numpy(), 'necrosis',
                                       list(model['cv_auroc']), self.config, 4), .02)
        self.assertEqual(model['chosen'], expected)
        self.assertIn('tumor', model['chosen'])
        self.assertEqual(model['train_n'], len(frame))
        moved = frame.assign(fold=np.random.default_rng(2).permutation(frame.fold.to_numpy()))
        again = final_model(moved, 'necrosis', self.config, seed=4)
        self.assertEqual(again['chosen'], model['chosen'])
        np.testing.assert_allclose(predict_members(again['members'], frame, 'necrosis'),
                                   predict_members(model['members'], frame, 'necrosis'))
        grade = final_model(frame, 'grade', self.config, seed=4)
        self.assertEqual(grade['train_n'], int((frame.grade >= 0).sum()))  # masked labels excluded


def write_comparison(directory: Path, rows: list[dict]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    full = []
    for row in rows:
        for metric in ['auroc', 'macro_f1', 'balanced_accuracy']:
            full.append({**row, 'metric': metric, 'valid_n': 50} if metric == 'auroc' else
                        {**row, 'metric': metric, 'original_value': .6, 'improved_value': .62, 'difference': .02,
                         'ci_lower': -.05, 'ci_upper': .09, 'valid_n': 50})
    columns = ['task', 'metric', 'original', 'original_value', 'improved_value', 'difference', 'ci_lower',
               'ci_upper', 'valid_n']  # the header compare() always writes
    pd.DataFrame(full, columns=columns).to_csv(directory / 'comparison.csv', index=False)


class VerdictTests(unittest.TestCase):
    def test_winner_needs_auroc_ci_excluding_zero(self):
        def row(task, original, old, new, low, high):
            return {'task': task, 'original': original, 'original_value': old, 'improved_value': new,
                    'difference': new - old, 'ci_lower': low, 'ci_upper': high}
        with tempfile.TemporaryDirectory() as tmp:
            write_comparison(Path(tmp), [
                row('subtype', 'unest_frozen', .70, .80, .03, .17), row('subtype', 'resnet18', .65, .80, .05, .25),
                row('grade', 'unest_frozen', .75, .68, -.12, -.02),
                row('necrosis', 'unest_frozen', .70, .72, -.04, .08)])
            frame, sentence = verdict(tmp)
        rows = frame.set_index('task')
        self.assertEqual(rows.loc['subtype', 'best original'], 'unest_frozen')  # highest original AUROC
        self.assertEqual(rows.loc['subtype', 'winner'], 'New is better')
        self.assertEqual(rows.loc['grade', 'winner'], 'Original is better')
        self.assertEqual(rows.loc['necrosis', 'winner'], 'Too close to call (new slightly ahead)')
        self.assertTrue(rows.loc['stage', 'winner'].startswith('No verdict yet'))
        self.assertTrue(pd.isna(rows.loc['stage', 'new AUROC']))  # missing scores stay missing
        self.assertEqual(rows.loc['subtype', 'AUROC new - old (95% CI)'], '+0.100 (+0.030 to +0.170)')
        self.assertIn('new model won 1 of 3 tasks and the original won 1; 1 was too close to call', sentence)
        self.assertIn(f'new {np.mean([.80, .68, .72]):.3f}, best original {np.mean([.70, .75, .70]):.3f}', sentence)
        self.assertIn('No verdict yet for: stage', sentence)

    def test_no_verdict_without_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame, sentence = verdict(Path(tmp) / 'missing')
            self.assertIsNone(frame)
            self.assertTrue(sentence.startswith('No verdict yet'))
            write_comparison(Path(tmp) / 'empty', [])
            frame, sentence = verdict(Path(tmp) / 'empty')
            self.assertTrue(frame.winner.str.startswith('No verdict yet').all())
            self.assertTrue(sentence.startswith('No verdict yet'))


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
        scans = root / 'scans'
        scans.mkdir()
        for pid in records.patient_id:  # placeholder scan files: only their signatures are used
            (scans / f'{pid}_ct.nii.gz').write_bytes(pid.encode())
            (scans / f'{pid}_seg.nii.gz').write_bytes(pid.encode())
        records['arterial_path'] = [str(scans / f'{p}_ct.nii.gz') for p in records.patient_id]
        records['segmentation_path'] = [str(scans / f'{p}_seg.nii.gz') for p in records.patient_id]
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
        from src.improved_run import tumor_provenance
        from src.utils import write_json
        self.tumor.to_csv(out / 'tumor_features.csv', index=False)  # stands in for features from scans
        write_json(out / 'tumor_features_provenance.json', tumor_provenance(self.records, {'tumor_label': 2}))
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

    def test_plots_importance_and_saved_models(self):
        import joblib
        out = Path(self.tmp.name) / 'improved_outputs'
        unest = (self.records.patient_id.tolist(), np.random.default_rng(1).normal(size=(len(self.records), 40)))
        run_improved({**self.improved, 'output_dir': str(out)}, self.config, tumor_table=self.tumor, unest=unest)
        for task in TASKS:
            for name in ['curves.png', 'confusion_matrix.png', 'roc_old_vs_new.png']:
                self.assertGreater((out / 'figures' / task / name).stat().st_size, 1000, (task, name))
            table = pd.read_csv(out / 'importance' / f'{task}_importance.csv')
            self.assertTrue(table.note.str.contains('not causes').all())
            self.assertTrue(table.feature.str.startswith('tf_').any())
            self.assertFalse(table.feature.str.startswith('unest_').any())
            self.assertTrue((out / 'importance' / f'{task}_importance.png').exists())
        bundle = joblib.load(out / FINAL_MODELS)
        self.assertEqual(set(bundle['models']), set(TASKS))
        selection = json.loads((out / 'final_models/final_models.json').read_text())
        for task, model in bundle['models'].items():
            self.assertEqual(selection['tasks'][task]['chosen'], model['chosen'])
            for pipeline, columns in model['members']:
                self.assertIn('prep', pipeline.named_steps)  # scalers / PCA saved inside each pipeline
                check_inputs(columns)

    def improved_models(self):
        out = Path(self.tmp.name) / 'inference_models'
        if not (out / FINAL_MODELS).exists():
            run_improved({**self.improved, 'output_dir': str(out)}, self.config, no_unest=True, tumor_table=self.tumor)
        return out / FINAL_MODELS

    def patient_files(self, name, **phantom_args):
        directory = Path(self.tmp.name) / name
        directory.mkdir(exist_ok=True)
        ct, mask = phantom((1, 1, 2), noise=5, **phantom_args)
        nib.save(ct, directory / 'ct.nii.gz')
        nib.save(mask, directory / 'mask.nii.gz')
        (directory / 'clinical.json').write_text(json.dumps({'age_at_nephrectomy': 61, 'body_mass_index': 30.5,
            'radiographic_size': 3.1, 'gender': 'female', 'smoking_history': 'never_smoked'}))
        return [str(directory / f) for f in ['ct.nii.gz', 'mask.nii.gz', 'clinical.json']]

    def test_improved_inference_on_new_patient(self):
        from src.improved_infer import infer_improved
        models = self.improved_models()
        ct, mask, clinical = self.patient_files('patient')
        result = infer_improved(str(models), ct, mask, clinical)
        self.assertEqual(set(result['outcomes']), set(TASKS))
        for task in ['subtype', 'necrosis', 'stage']:
            self.assertAlmostEqual(sum(result['outcomes'][task]['probabilities'].values()), 1, places=6)
            self.assertIn(result['outcomes'][task]['improved_stage_decision'], {'keep original', 'use improved'})
        self.assertAlmostEqual(result['tumor_features']['volume_ml'], 4 / 3 * np.pi * RADIUS ** 3 / 1000, delta=1.5)
        chromophobe = infer_improved(str(models), ct, mask, clinical, known_subtype='chromophobe')
        self.assertIsNone(chromophobe['outcomes']['grade']['prediction'])
        self.assertIsNone(chromophobe['outcomes']['grade']['probabilities'])
        if result['outcomes']['subtype']['prediction'] != 'chromophobe':
            self.assertIsNotNone(result['outcomes']['grade']['prediction'])

    def test_improved_inference_applies_original_qc(self):
        from src.improved_infer import infer_improved
        models = self.improved_models()
        ct, mask, clinical = self.patient_files('border', offset=(0, 0, 32))  # tumor runs off the scan
        with self.assertRaisesRegex(ValueError, 'Tumor touches source border'):
            infer_improved(str(models), ct, mask, clinical)
        flat = Path(self.tmp.name) / 'flat'
        flat.mkdir(exist_ok=True)
        image = np.random.default_rng(1).normal(-100, 5, (60, 60, 6)).astype(np.float32)  # 6 slices < min_slices 8
        labels = np.zeros(image.shape, np.uint8)
        labels[25:35, 25:35, 2:4], image[25:35, 25:35, 2:4] = 2, 80  # tumor clear of every border
        nib.save(nib.Nifti1Image(image, np.diag([1, 1, 5, 1.])), flat / 'ct.nii.gz')
        nib.save(nib.Nifti1Image(labels, np.diag([1, 1, 5, 1.])), flat / 'mask.nii.gz')
        with self.assertRaisesRegex(ValueError, 'INSUFFICIENT_SLICES'):
            infer_improved(str(models), str(flat / 'ct.nii.gz'), str(flat / 'mask.nii.gz'), clinical)

    def test_infer_script_unchanged_without_improved(self):
        from scripts import infer_updated
        base = ['--arterial', 'a.nii', '--segmentation', 's.nii', '--clinical', 'c.json']
        with mock.patch.object(infer_updated, 'infer_updated', return_value={'ok': 1}) as original, \
                mock.patch('src.improved_infer.infer_improved') as improved, mock.patch('builtins.print'):
            infer_updated.main(['--checkpoint', 'm.pt', *base, '--known-subtype', 'papillary'])
            original.assert_called_once_with('m.pt', 'a.nii', 's.nii', 'c.json', 'papillary')
            improved.assert_not_called()
        with mock.patch('sys.stderr'), self.assertRaises(SystemExit):
            infer_updated.main(base)  # --checkpoint still required without --improved
        with mock.patch.object(infer_updated, 'infer_updated') as original, \
                mock.patch('src.improved_infer.infer_improved', return_value={'ok': 1}) as improved, \
                mock.patch('builtins.print'):
            infer_updated.main(['--improved', *base])
            improved.assert_called_once_with('outputs/improved_01/final_models/improved_models.joblib',
                                             'a.nii', 's.nii', 'c.json', None)
            infer_updated.main([*base, '--improved', 'custom.joblib'])
            self.assertEqual(improved.call_args.args[0], 'custom.joblib')
            original.assert_not_called()

    def test_verdict_at_top_of_report(self):
        generate_updated_report(self.config, self.run_dir, improved_dir=Path(self.tmp.name) / 'never_run')
        report = (self.run_dir / 'research_report.md').read_text()
        lines = [line for line in report.split('\n') if line.strip()]
        self.assertEqual(lines[1], VERDICT_TITLE)
        self.assertIn('No verdict yet: the improved stage has not been run', report)
        self.assertLess(report.index(VERDICT_TITLE), report.index('Status:'))
        out = Path(self.tmp.name) / 'verdict_run'
        run_improved({**self.improved, 'output_dir': str(out)}, self.config, no_unest=True, tumor_table=self.tumor)
        generate_updated_report(self.config, self.run_dir, improved_dir=out)
        report = (self.run_dir / 'research_report.md').read_text()
        frame, sentence = verdict(out)
        self.assertIn(sentence, report)
        self.assertIn('Average AUROC', sentence)
        self.assertIn('new model (outer folds)', report)
        self.assertNotIn('not recorded', report)
        for task in TASKS:
            winner = frame.set_index('task').loc[task, 'winner']
            self.assertIn(f'| {winner} |', report)
            self.assertTrue(winner.startswith(('New is better', 'Original is better', 'Too close to call')))
        self.assertLess(report.index(VERDICT_TITLE), report.index('## A.'))


if __name__ == '__main__':
    unittest.main()
