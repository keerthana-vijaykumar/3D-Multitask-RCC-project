"""Subtype round 05: extra-phase alignment and features on synthetic scans with known answers, the model rule,
leakage of missing scans, test-label isolation, reproduction of subtype_02 and outputs."""
import json, tempfile, unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from src import extra_phase_features as xp
from src import subtype02 as s2
from src import subtype05 as s5
from src.tumor_features import resample_pair
from tests.test_subtype_02 import FAST, synthetic_frame, tree_digest

# Phantom anatomy in world millimetres (RAS): a kidney block with a sphere tumor at one end, in fat.
FAT, CORTEX, MEDULLA = -100.0, 200.0, 100.0
ARTERIAL_TUMOR = 120.0


def anatomy(points, offset=(0., 0., 0.)):
    """Labels at world points (N x 3) for anatomy displaced by ``offset`` mm: 0 fat, 1 kidney, 2 tumor, plus
    each kidney voxel's depth below the kidney surface."""
    p = points - np.asarray(offset)
    kidney = (p[:, 0] >= 30) & (p[:, 0] < 90) & (np.abs(p[:, 1] - 50) < 15) & (np.abs(p[:, 2] - 50) < 15)
    tumor = np.linalg.norm(p - np.array([95., 50., 50.]), axis=1) <= 12
    labels = np.zeros(len(p), np.int16)
    labels[kidney] = 1
    labels[tumor] = 2
    depth = np.minimum.reduce([p[:, 0] - 30, 15 - np.abs(p[:, 1] - 50), 15 - np.abs(p[:, 2] - 50)])
    return labels, depth


def volume(shape, voxel, origin, values, offset=(0., 0., 0.)):
    """NIfTI image sampling the phantom on a grid; ``values`` maps (labels, depth) to HU."""
    affine = np.diag([*voxel, 1.0])
    affine[:3, 3] = origin
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing='ij'), -1).reshape(-1, 3)
    world = idx * np.asarray(voxel) + np.asarray(origin)
    labels, depth = anatomy(world, offset)
    return nib.Nifti1Image(values(labels, depth).reshape(shape).astype(np.float32), affine), labels.reshape(shape)


def arterial_values(labels, depth):
    hu = np.full(labels.shape, FAT, np.float32)
    hu[labels == 1] = np.where(depth[labels == 1] <= 5, CORTEX, MEDULLA)
    hu[labels == 2] = ARTERIAL_TUMOR
    return hu


def phase_values(kidney_hu, tumor_hu, fat=FAT):
    def f(labels, depth):
        hu = np.full(labels.shape, fat, np.float32)
        hu[labels == 1] = kidney_hu
        hu[labels == 2] = tumor_hu
        return hu
    return f


def arterial_case():
    ct, labels = volume((140, 100, 100), (1., 1., 1.), (0., 0., 0.), arterial_values)
    mask = nib.Nifti1Image(labels, ct.affine)
    grid_ct, grid_labels, affine = xp.arterial_grid(ct, mask)
    return ct, mask, grid_ct, grid_labels, affine


def extra_scan(offset, voxel=(1., 1., 1.), kidney_hu=30., tumor_hu=35., origin=(-40., -40., -40.), shape=None):
    shape = shape or tuple(int(round(220 / v)) for v in voxel)
    image, _ = volume(shape, voxel, origin, phase_values(kidney_hu, tumor_hu), offset)
    return image


class ExtraPhaseMeasurementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ct, cls.mask, cls.grid_ct, cls.labels, cls.affine = arterial_case()

    def test_arterial_grid_is_the_subtype02_grid(self):
        image, labels = volume((140, 100, 40), (1., 1., 2.5), (0., 0., 0.), arterial_values)
        mask = nib.Nifti1Image(labels, image.affine)
        ct, lab, affine = xp.arterial_grid(image, mask)
        ref_ct, ref_lab = resample_pair(image, mask)
        np.testing.assert_array_equal(ct, ref_ct)
        np.testing.assert_array_equal(lab, ref_lab)
        np.testing.assert_allclose(affine[:3, :3], np.eye(3))

    def test_known_shift_is_recovered_and_values_measured(self):
        result = xp.measure_series(self.grid_ct, self.labels, self.affine, extra_scan((3., -5., 4.)), True)
        self.assertEqual(result['shift'], [3, -5, 4])
        self.assertTrue(result['usable'], result['reasons'])
        tumor, _ = xp.shrunk_tumor(self.labels)
        from src import enhancement_features as enh
        cortex, _ = enh.cortex_mask(self.labels)
        self.assertAlmostEqual(xp.phase_values(result['aligned'], tumor, cortex)[0], 35.0, places=4)
        self.assertAlmostEqual(xp.phase_values(result['aligned'], tumor, cortex)[1], 30.0, places=4)
        arterial = xp.phase_values(self.grid_ct, tumor, cortex)
        self.assertAlmostEqual(arterial[0], ARTERIAL_TUMOR, places=4)
        f = xp.features(arterial, (35.0, 30.0), None)
        self.assertAlmostEqual(f['nc_tumor_hu'], 35.0)
        self.assertAlmostEqual(f['washin_tumor'], ARTERIAL_TUMOR - 35.0)
        self.assertAlmostEqual(f['washin_ratio'], (ARTERIAL_TUMOR - 35.0) / (CORTEX - 30.0), places=4)
        self.assertTrue(np.isnan(f['late_ratio']))

    def test_non_integer_shift_on_thick_slices_is_recovered_within_1mm(self):
        result = xp.measure_series(self.grid_ct, self.labels, self.affine,
                                   extra_scan((2.4, 0., -6.6), voxel=(0.8, 0.8, 3.0)), True)
        np.testing.assert_allclose(result['shift'], [2.4, 0., -6.6], atol=1.0)

    def test_shift_beyond_the_limit_is_missing(self):
        result = xp.measure_series(self.grid_ct, self.labels, self.affine, extra_scan((31., 0., 0.)), True)
        self.assertFalse(result['usable'])
        self.assertIn('shift_limit', result['reasons'])
        self.assertEqual(max(abs(v) for v in result['shift']), 25)

    def test_different_frame_of_reference_is_missing_without_alignment(self):
        result = xp.measure_series(self.grid_ct, self.labels, self.affine, None, False)
        self.assertEqual((result['usable'], result['reasons'], result['aligned']),
                         (False, ['different_frame_of_reference'], None))

    def test_scan_that_misses_part_of_the_tumor_is_missing(self):
        # Field ends at x = 100 mm; the tumor reaches x = 107 mm.
        image = extra_scan((0., 0., 0.), origin=(-40., -40., -40.), shape=(140, 220, 220))
        result = xp.measure_series(self.grid_ct, self.labels, self.affine, image, True)
        self.assertFalse(result['usable'])
        self.assertIn('tumor_not_covered', result['reasons'])

    def test_kidney_on_fat_is_missing(self):
        result = xp.measure_series(self.grid_ct, self.labels, self.affine, extra_scan((0., 0., 0.), kidney_hu=-60.), True)
        self.assertFalse(result['usable'])
        self.assertIn('kidney_on_fat', result['reasons'])
        self.assertGreater(result['kidney_fat_fraction'], 0.9)

    def test_tumor_mask_is_shrunk_by_2mm_unless_too_small(self):
        tumor, shrunk = xp.shrunk_tumor(self.labels)
        full = self.labels == 2
        self.assertTrue(shrunk)
        self.assertTrue((tumor <= full).all())
        from scipy import ndimage
        depth = ndimage.distance_transform_edt(np.pad(full, 1))[1:-1, 1:-1, 1:-1]
        np.testing.assert_array_equal(tumor, full & (depth > 2))
        small = np.zeros((20, 20, 20), np.int16)
        small[8:12, 8:12, 8:12] = 2
        tumor, shrunk = xp.shrunk_tumor(small)
        self.assertFalse(shrunk)
        self.assertEqual(int(tumor.sum()), 64)

    def test_feature_rules(self):
        f = xp.features((100., 150.), (40., 140.), (80., 0.))
        self.assertTrue(np.isnan(f['washin_ratio']))  # cortex wash-in 10 HU < 20
        self.assertAlmostEqual(f['washin_tumor'], 60.)
        self.assertTrue(np.isnan(f['late_ratio']) and np.isnan(f['late_ratio_change']))
        self.assertAlmostEqual(f['late_change'], 20.)
        f = xp.features((100., 150.), None, (80., 120.))
        self.assertTrue(all(np.isnan(f[c]) for c in xp.PHASE_FEATURES['noncontrast']))
        self.assertAlmostEqual(f['late_ratio'], 80 / 120)
        self.assertAlmostEqual(f['late_ratio_change'], 80 / 120 - 100 / 150)

    def test_quality_checks_never_see_labels(self):
        records = pd.DataFrame({'patient_id': ['KiTS-00001'], 'arterial_path': ['a'], 'segmentation_path': ['b'],
                                'subtype': [0]})
        with self.assertRaisesRegex(ValueError, 'must not see labels'):
            xp.measure_cohort(records, 'nowhere')

    def test_phase_rule_for_the_loader_is_restored(self):
        from src import series_finder
        with xp._any_phase():
            self.assertEqual(series_finder.phase('noncontrast'), 'arterial')
        self.assertEqual(series_finder.phase('noncontrast'), 'other')
        self.assertEqual((xp.phase_of('noncontrast'), xp.phase_of('late'), xp.phase_of('arterial')),
                         ('noncontrast', 'late', None))


def frame_with_new(n=150, seed=0, signal=False, new_signal=False, availability=None):
    frame = synthetic_frame(n, seed, signal)
    rng = np.random.default_rng(seed + 100)
    other = (frame.subtype > 0).to_numpy()
    for c in s5.NEW:
        frame[c] = rng.normal(size=n) + (2.0 * other if new_signal else 0)
    nc = rng.random(n) < 0.6 if availability is None else availability
    late = rng.random(n) < 0.5 if availability is None else availability
    frame.loc[~nc, xp.PHASE_FEATURES['noncontrast']] = np.nan
    frame.loc[~late, xp.PHASE_FEATURES['late']] = np.nan
    frame['noncontrast_usable'], frame['late_usable'] = nc, late
    return frame


class ModelRuleTests(unittest.TestCase):
    def test_old_version_is_exactly_the_subtype02_candidate(self):
        frame = frame_with_new()
        y = s2.target_labels(frame.subtype, 'clear_cell_vs_other')
        train, test = frame.iloc[:120], frame.iloc[120:]
        for candidate in s2.CANDIDATES:
            np.testing.assert_array_equal(s5.fit_variant(candidate, False, train, y[:120], test, 2, FAST),
                                          s2.fit_predict(candidate, train, y[:120], test, 2, FAST))

    def test_new_features_go_to_the_planned_parts(self):
        self.assertEqual(s5.parts_with_new('clinical'), ['clinical'])
        self.assertEqual(s5.parts_with_new('enhancement'), ['enhancement'])
        self.assertEqual(s5.parts_with_new('avg_enhancement_unest'), ['enhancement'])
        self.assertEqual(s5.parts_with_new('avg_enhancement_cte_unest'), ['enhancement', 'clinical_tumor_enhancement'])
        frame = frame_with_new()
        for part in ('clinical', 'enhancement', 'clinical_tumor_enhancement'):
            _, old_columns = s2.build(part, frame, 100, {})
            _, columns = s5.build_new(part, frame, 100, {})
            self.assertEqual(columns, old_columns + s5.NEW)
        with self.assertRaises(ValueError):
            s5.build_new('unest_pca', frame, 100, {})

    def test_missing_scans_add_no_signal(self):
        # Scan availability equals tumor type, but the measured values carry nothing (all the same).
        frame = frame_with_new(signal=True, availability=None)
        other = (frame.subtype > 0).to_numpy()
        for c in s5.NEW:
            frame[c] = np.where(other, 5.0, np.nan)
        frame['noncontrast_usable'] = frame['late_usable'] = other
        y = other.astype(int)
        train, test = frame.iloc[:120], frame.iloc[120:]
        pipeline, columns = s5.build_new('enhancement', train, 120, FAST)
        pipeline.fit(train[columns], y[:120])
        transformed = pipeline.named_steps['prep'].transform(test[columns])
        self.assertEqual(transformed.shape[1], len(columns))  # no missing-indicator columns
        np.testing.assert_array_equal(transformed[:, -len(s5.NEW):], 0)
        for candidate in ('enhancement', 'avg_enhancement_cte_unest', 'clinical'):
            np.testing.assert_allclose(s5.fit_variant(candidate, True, train, y[:120], test, 2, FAST),
                                       s5.fit_variant(candidate, False, train, y[:120], test, 2, FAST), atol=1e-6)
        # Imputation uses only the training patients who have the scan.
        frame2 = frame_with_new(seed=4)
        pipe, cols = s5.build_new('clinical', frame2.iloc[:100], 100, FAST)
        pipe.fit(frame2.iloc[:100][cols], frame2.subtype.iloc[:100].to_numpy() > 0)
        imputer = pipe.named_steps['prep'].named_transformers_['extra_phase'].named_steps['impute']
        np.testing.assert_allclose(imputer.statistics_, frame2.iloc[:100][s5.NEW].mean(skipna=True).to_numpy())

    def test_test_fold_labels_are_never_used(self):
        frame = frame_with_new(signal=True, new_signal=True)
        y = s2.target_labels(frame.subtype, 'clear_cell_vs_other')
        folds = frame.fold.to_numpy(int)
        chosen = {f: c for f, c in zip(range(5), ['enhancement', 'clinical', 'avg_enhancement_cte_unest',
                                                   'avg_enhancement_unest', 'clinical_tumor_enhancement'])}
        g1, a1, _ = s5.nested_05(frame, y, folds, 2, FAST, 1, chosen)
        shuffled = y.copy()
        test = folds == 3
        shuffled[test] = 1 - shuffled[test]
        g2, a2, _ = s5.nested_05(frame, shuffled, folds, 2, FAST, 1, chosen)
        np.testing.assert_array_equal(g1[test], g2[test])
        np.testing.assert_array_equal(a1[test], a2[test])

    def test_new_version_is_used_only_with_enough_inner_gain(self):
        frame = frame_with_new(new_signal=True)
        y = s2.target_labels(frame.subtype, 'clear_cell_vs_other')
        folds = frame.fold.to_numpy(int)
        chosen = dict.fromkeys(range(5), 'clinical')
        _, _, log = s5.nested_05(frame, y, folds, 2, FAST, 1, chosen)
        self.assertTrue(all(r['used_new'] for r in log))
        gated, always, log = s5.nested_05(frame, y, folds, 2, {**FAST, 'min_auroc_gain': 1.0}, 1, chosen)
        self.assertFalse(any(r['used_new'] for r in log))
        old = np.vstack([s2.fit_predict('clinical', frame[folds != f], y[folds != f], frame[folds == f], 2, FAST)
                         for f in range(5)])
        order = np.concatenate([np.flatnonzero(folds == f) for f in range(5)])
        np.testing.assert_array_equal(gated[order], old)

    def test_reproduction_must_be_exact(self):
        frame = frame_with_new().drop(columns=s5.NEW + ['noncontrast_usable', 'late_usable'])
        folds = frame.fold.to_numpy(int)
        probs, rows = {}, []
        for target, classes in s2.TARGETS.items():
            y = s2.target_labels(frame.subtype, target)
            p, log = s2.nested_predictions(frame, y, folds, len(classes), FAST, 7)
            probs[target] = p.tolist()
            rows += [{'target': target, **r} for r in log]
        saved = {'patient_ids': frame.patient_id.tolist(), 'folds': folds.tolist(), 'probabilities': probs}
        result = s5.reproduce_subtype02(frame, saved, pd.DataFrame(rows), FAST, 7)
        self.assertEqual(set(result), set(s2.TARGETS))
        bad = json.loads(json.dumps(saved))
        bad['probabilities']['three_type'][0][0] += 1e-9
        with self.assertRaises(s5.ReproductionError):
            s5.reproduce_subtype02(frame, bad, pd.DataFrame(rows), FAST, 7)

    def test_shuffle_stays_within_patients_who_have_the_scan(self):
        frame = frame_with_new()
        out = s5.shuffle_within_available(frame, np.random.default_rng(0))
        pd.testing.assert_frame_equal(out[s5.NEW].isna(), frame[s5.NEW].isna())
        for c in s5.NEW:
            np.testing.assert_allclose(np.sort(out[c].dropna()), np.sort(frame[c].dropna()))
        self.assertFalse(np.allclose(out['nc_tumor_hu'].fillna(0), frame['nc_tumor_hu'].fillna(0)))
        # Each phase's three features move together.
        nc = xp.PHASE_FEATURES['noncontrast']
        rows = set(map(tuple, frame[nc].dropna().round(12).to_numpy()))
        self.assertEqual(set(map(tuple, out[nc].dropna().round(12).to_numpy())), rows)

    def test_config_matches_the_plan(self):
        config = json.loads(Path('configs/subtype_05.yaml').read_text())
        sub02 = json.loads(Path('configs/subtype_02.yaml').read_text())
        self.assertEqual(config['output_dir'], 'outputs/subtype_05')
        self.assertEqual(config['models'], sub02['models'])
        self.assertEqual(config['repeat_split_seeds'], sub02['repeat_split_seeds'])
        self.assertEqual((config['seed'], config['bootstrap_samples'], config['shuffles']), (2026, 1000, 20))
        e = config['extra_phase']
        self.assertEqual((e['max_shift_mm'], e['fat_hu'], e['max_fat_fraction'], e['erode_mm'], e['min_eroded_voxels'],
                          e['min_cortex_washin_hu']), (25, -20, 0.05, 2, 100, 20))


class RunTests(unittest.TestCase):
    def test_end_to_end_writes_only_its_own_outputs(self):
        frame = frame_with_new(n=90, signal=True, new_signal=True)
        rng = np.random.default_rng(1)
        for task in ('grade', 'necrosis', 'stage'):
            frame[task] = rng.integers(0, 2, len(frame))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            original_out, improved_out = tmp / 'original', tmp / 'improved'
            original_out.mkdir()
            improved_out.mkdir()
            from src.updated_data import balanced_folds
            from src import enhancement_features as enh
            frame['fold'] = balanced_folds(frame, 5, 7)
            manifest = frame.drop(columns=[c for c in frame if c.startswith(('enh_', 'tf_', 'unest_')) or c == 'cortex_hu'
                                           or c in s5.NEW or c.endswith('_usable')])
            manifest.assign(arterial_path='a', segmentation_path='b').to_csv(original_out / 'dataset_manifest.csv', index=False)
            enhancement = frame[['patient_id', *enh.FEATURES]].assign(cortex_source=enh.CORTEX, cortex_voxels=900,
                                                                      tumor_voxels=500, nondark_voxels=400)
            tumor = frame.set_index('patient_id')[[f'tf_f{i}' for i in range(4)]].rename(columns=lambda c: c[3:])
            unest = frame.set_index('patient_id')[[f'unest_{i}' for i in range(30)]]
            ids = sorted(frame.patient_id)
            y = frame.set_index('patient_id').loc[ids, 'subtype'].to_numpy(int)
            references = {name: (ids, y, rng.dirichlet([1, 1, 1], len(ids))) for name in
                          ('resnet18', 'unest_frozen', 'clinical_only', 'improved_01')}
            original = {'output_dir': str(original_out), 'seed': 7, 'training': {'folds': 5},
                        'preprocessing': {'tumor_label': 2}, 'dicom_root': 'nowhere'}
            sub02 = {'output_dir': str(tmp / 'subtype_02'), 'seed': 2026, 'bootstrap_samples': 0, 'models': FAST,
                     'repeat_split_seeds': [11, 12]}
            s2.run(sub02, original, {'output_dir': str(improved_out)}, enhancement=enhancement, tumor=tumor,
                   unest=unest, references=references)
            before = tree_digest(tmp)
            seen = {}

            def fake_measure(records, dicom_root, settings, overlay_dir, workers):
                seen['columns'] = list(records.columns)
                f = frame.set_index('patient_id').loc[records.patient_id]
                table = f[s5.NEW + ['noncontrast_usable', 'late_usable']].reset_index()
                table['arterial_cortex_hu'] = f['cortex_hu'].to_numpy()
                table['tumor_mask'] = 'shrunk'
                table['arterial_kidney_fat_fraction'] = 0.02
                quality = []
                for pid, r in f.iterrows():
                    for phase in xp.PHASES:
                        if rng.random() < 0.8:
                            quality.append({'patient_id': pid, 'phase': phase, 'usable': bool(r[f'{phase}_usable']),
                                            'reasons': '' if r[f'{phase}_usable'] else 'kidney_on_fat',
                                            'shift_x': 1, 'shift_y': -2, 'shift_z': 3, 'kidney_fat_fraction': 0.1})
                return table, pd.DataFrame(quality)

            config = {'output_dir': str(tmp / 'subtype_05'), 'seed': 2026, 'bootstrap_samples': 20, 'models': FAST,
                      'repeat_split_seeds': [11], 'shuffles': 2, 'workers': 1}
            summary = s5.run(config, original, {'output_dir': str(improved_out)}, sub02, measure=fake_measure,
                             enhancement=enhancement, tumor=tumor, unest=unest)
            self.assertEqual(seen['columns'], ['patient_id', 'arterial_path', 'segmentation_path'])
            after = tree_digest(tmp)
            self.assertEqual({k: v for k, v in after.items() if not k.startswith('subtype_05')}, before)
            out = tmp / 'subtype_05'
            for name in ('report.md', 'summary.json', 'model_selection.csv', 'oof_predictions.json', 'leak_shuffles.csv',
                         'repeated_splits.csv', 'extra_phase_features.csv', 'extra_phase_quality.csv'):
                self.assertTrue((out / name).exists(), name)
            self.assertTrue(summary['reproduced_subtype02'])
            self.assertTrue(all(r['subtype02_matches_saved'] for r in summary['repeats']))
            self.assertEqual(summary['adopt'], summary['main']['lower'] > 0)
            report = (out / 'report.md').read_text()
            for text in ('Main result', 'Verdict', 'Leak checks', 'needs confirming on other patients', 'Three types',
                         'Diagnostic for the kidney-on-fat rule'):
                self.assertIn(text, report)
            selection = pd.read_csv(out / 'model_selection.csv')
            self.assertTrue(selection.inner_old_matches_subtype02.all())


if __name__ == '__main__':
    unittest.main()
