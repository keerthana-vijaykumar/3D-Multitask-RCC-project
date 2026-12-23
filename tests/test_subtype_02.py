"""Subtype round 02: enhancement features on synthetic scans with known answers, models, leakage and outputs."""
import hashlib, json, tempfile, unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

from src import enhancement_features as enh
from src import subtype02 as s2

CORTEX_HU, MEDULLA_HU, NEAR_TUMOR_HU = 200.0, 100.0, 999.0
BRIGHT, DARK = 120.0, 20.0


def kidney_phantom(bright_fraction=0.2, field=(110, 70, 70), cavity=False):
    """1 mm grid: a kidney block (label 1) with a sphere tumor (label 2) at one end, in fat.

    Kidney voxels within 5 mm of the outer surface = CORTEX_HU, deeper = MEDULLA_HU, and any kidney voxel
    within 4 mm of the tumor = NEAR_TUMOR_HU (must be excluded). Tumor voxels: an exact fraction BRIGHT,
    the rest DARK. Returns ct, labels and the number of bright tumor voxels.
    """
    shape = np.array(field)
    grid = np.stack(np.meshgrid(*[np.arange(n, dtype=float) for n in shape], indexing='ij'), -1)
    labels = np.zeros(shape, np.int16)
    ct = np.full(shape, -100., np.float32)
    kidney = (grid[..., 0] >= 15) & (grid[..., 0] < 75) & (np.abs(grid[..., 1] - 35) < 15) & (np.abs(grid[..., 2] - 35) < 15)
    tumor = np.linalg.norm(grid - np.array([80., 35., 35.]), axis=-1) <= 12
    labels[kidney] = 1
    labels[tumor] = 2
    if cavity:  # enclosed unlabelled cavity (like sinus fat) deep inside the kidney
        hole = (np.abs(grid[..., 0] - 40) < 6) & (np.abs(grid[..., 1] - 35) < 4) & (np.abs(grid[..., 2] - 35) < 4)
        labels[hole] = 0
    k = labels == 1
    organ = ndimage.binary_fill_holes(np.pad(k | tumor, 1))[1:-1, 1:-1, 1:-1]
    depth = ndimage.distance_transform_edt(np.pad(organ, 1))[1:-1, 1:-1, 1:-1]
    from_tumor = ndimage.distance_transform_edt(~tumor)
    ct[k] = np.where(depth[k] <= 5, CORTEX_HU, MEDULLA_HU)
    ct[k & (from_tumor <= 4)] = NEAR_TUMOR_HU
    idx = np.argwhere(tumor)
    n_bright = int(round(bright_fraction * len(idx)))
    values = np.full(len(idx), DARK, np.float32)
    values[:n_bright] = BRIGHT
    ct[tuple(idx.T)] = values
    return ct, labels, n_bright


class EnhancementKnownAnswerTests(unittest.TestCase):
    def test_exact_values_on_1mm_grid(self):
        ct, labels, k = kidney_phantom()
        n = int((labels == 2).sum())
        f = k / n
        out = enh.measure(ct, labels)
        mean, std = f * BRIGHT + (1 - f) * DARK, (BRIGHT - DARK) * np.sqrt(f * (1 - f))
        self.assertEqual(out['cortex_source'], enh.CORTEX)
        self.assertGreaterEqual(out['cortex_voxels'], 500)
        self.assertEqual(out['cortex_hu'], CORTEX_HU)  # medulla and near-tumor kidney excluded
        expected = {'enh_mean_ratio': mean / CORTEX_HU, 'enh_p90_ratio': BRIGHT / CORTEX_HU,
                    'enh_mean_diff': mean - CORTEX_HU, 'enh_p90_diff': BRIGHT - CORTEX_HU,
                    'enh_top10_ratio': BRIGHT / CORTEX_HU, 'enh_nondark_ratio': BRIGHT / CORTEX_HU,
                    'enh_std_ratio': std / CORTEX_HU}
        for name, value in expected.items():
            self.assertAlmostEqual(out[name], value, places=5, msg=name)
        self.assertEqual(out['tumor_voxels'], n)
        self.assertEqual(out['nondark_voxels'], k)

    def test_top10_and_nondark_differ_when_few_bright_voxels(self):
        ct, labels, k = kidney_phantom(bright_fraction=0.05)
        n = int((labels == 2).sum())
        out = enh.measure(ct, labels)
        top = int(np.ceil(0.1 * n))
        self.assertAlmostEqual(out['enh_top10_ratio'], (k * BRIGHT + (top - k) * DARK) / top / CORTEX_HU, places=5)
        self.assertAlmostEqual(out['enh_nondark_ratio'], BRIGHT / CORTEX_HU, places=6)
        self.assertAlmostEqual(out['enh_p90_ratio'], DARK / CORTEX_HU, places=6)

    def test_cortex_rule_geometry(self):
        ct, labels, _ = kidney_phantom()
        cortex, source = enh.cortex_mask(labels)
        self.assertEqual(source, enh.CORTEX)
        self.assertTrue((ct[cortex] == CORTEX_HU).all())
        self.assertFalse((labels[cortex] != 1).any())
        from_tumor = ndimage.distance_transform_edt(labels != 2)
        self.assertGreater(from_tumor[cortex].min(), 5)

    def test_enclosed_cavity_is_not_outer_surface(self):
        ct, labels, _ = kidney_phantom(cavity=True)
        cortex, _ = enh.cortex_mask(labels)
        hole = (labels == 0) & ndimage.binary_fill_holes(labels > 0)
        near_hole = ndimage.binary_dilation(hole, iterations=2) & (labels == 1)
        self.assertTrue(near_hole.any())
        self.assertFalse((cortex & near_hole).any())
        self.assertEqual(enh.measure(ct, labels)['cortex_hu'], CORTEX_HU)

    def test_fallback_uses_all_kidney_away_from_tumor_and_is_recorded(self):
        ct, labels, _ = kidney_phantom()
        kidney = labels == 1
        ct[kidney & (ct != NEAR_TUMOR_HU)] = 150.
        out = enh.measure(ct, labels, {'min_cortex_voxels': 10 ** 9})
        self.assertEqual(out['cortex_source'], enh.FALLBACK)
        self.assertEqual(out['cortex_hu'], 150.)
        from_tumor = ndimage.distance_transform_edt(labels != 2)
        self.assertEqual(out['cortex_voxels'], int((kidney & (from_tumor > 5)).sum()))

    def test_no_kidney_away_from_tumor_gives_undefined_features(self):
        ct, labels, _ = kidney_phantom()
        from_tumor = ndimage.distance_transform_edt(labels != 2)
        labels[(labels == 1) & (from_tumor > 5)] = 0
        out = enh.measure(ct, labels)
        self.assertEqual(out['cortex_source'], enh.NO_REFERENCE)
        self.assertTrue(all(np.isnan(out[name]) for name in enh.FEATURES))

    def test_non_positive_cortex_leaves_ratios_undefined(self):
        ct, labels, _ = kidney_phantom()
        ct[labels == 1] = -10.
        out = enh.measure(ct, labels)
        self.assertTrue(np.isnan(out['enh_mean_ratio']) and np.isnan(out['enh_std_ratio']))
        self.assertEqual(out['cortex_hu'], -10.)
        self.assertFalse(np.isnan(out['enh_mean_diff']))

    def test_other_kidney_is_ignored(self):
        ct, labels, _ = kidney_phantom(field=(110, 70, 110))
        other = (slice(20, 60), slice(25, 45), slice(85, 105))
        labels[other], ct[other] = 1, 500.
        self.assertEqual(enh.measure(ct, labels)['cortex_hu'], CORTEX_HU)

    def test_anisotropic_scan_is_resampled_to_1mm(self):
        spacing = np.array([0.8, 0.8, 2.5])
        field = np.array([110., 70., 70.])
        n = np.round(field / spacing).astype(int)
        grid = np.stack(np.meshgrid(*[np.arange(k) * s for k, s in zip(n, spacing)], indexing='ij'), -1)
        labels = np.zeros(n, np.int16)
        ct = np.full(n, -100., np.float32)
        kidney = (grid[..., 0] >= 15) & (grid[..., 0] < 75) & (np.abs(grid[..., 1] - 35) < 15) & (np.abs(grid[..., 2] - 35) < 15)
        tumor = np.linalg.norm(grid - np.array([80., 35., 35.]), axis=-1) <= 12
        labels[kidney], ct[kidney] = 1, CORTEX_HU
        labels[tumor], ct[tumor] = 2, 100.
        affine = np.diag([*spacing, 1.])
        out = enh.enhancement_features(nib.Nifti1Image(ct, affine), nib.Nifti1Image(labels, affine))
        self.assertEqual(out['cortex_source'], enh.CORTEX)
        self.assertAlmostEqual(out['cortex_hu'], CORTEX_HU, delta=1e-3)
        self.assertAlmostEqual(out['enh_mean_ratio'], 0.5, delta=0.05)
        self.assertAlmostEqual(out['enh_nondark_ratio'], 0.5, delta=0.05)

    def test_feature_table_names_failing_patient(self):
        records = pd.DataFrame({'patient_id': ['KiTS-00001'], 'arterial_path': ['a'], 'segmentation_path': ['b']})
        empty = nib.Nifti1Image(np.zeros((20, 20, 20), np.float32), np.eye(4))
        with self.assertRaisesRegex(RuntimeError, 'KiTS-00001'):
            enh.feature_table(records, loader=lambda a, b: (empty, nib.Nifti1Image(np.zeros((20, 20, 20), np.int16), np.eye(4))))


def synthetic_frame(n=150, seed=0, signal=False):
    rng = np.random.default_rng(seed)
    subtype = np.repeat([0, 1, 2], [n - 2 * (n // 6), n // 6, n // 6])
    rng.shuffle(subtype)
    frame = pd.DataFrame({'patient_id': [f'KiTS-{i:05d}' for i in range(n)],
                          'age_at_nephrectomy': rng.normal(60, 10, n), 'body_mass_index': rng.normal(29, 5, n),
                          'radiographic_size': rng.uniform(2, 10, n), 'gender': rng.choice(['male', 'female'], n),
                          'smoking_history': rng.choice(['never_smoked', 'current_smoker'], n),
                          'subtype': subtype, 'fold': np.arange(n) % 5})
    for name in enh.FEATURES:
        frame[name] = rng.normal(size=n)
    if signal:
        frame['enh_mean_ratio'] = np.choose(subtype, [1.0, -1.0, 0.0]) + 0.3 * rng.normal(size=n)
        frame['enh_std_ratio'] = np.choose(subtype, [0.0, 0.0, 1.5]) + 0.3 * rng.normal(size=n)
    for i in range(4):
        frame[f'tf_f{i}'] = rng.normal(size=n)
    for i in range(30):
        frame[f'unest_{i}'] = rng.normal(size=n)
    return frame


FAST = {'inner_repeats': 1, 'inner_folds': 3}


class ModelTests(unittest.TestCase):
    def test_targets_and_collapse(self):
        np.testing.assert_array_equal(s2.target_labels([0, 1, 2, 0], 'clear_cell_vs_other'), [0, 1, 1, 0])
        p = np.array([[.5, .3, .2], [.1, .6, .3]])
        np.testing.assert_allclose(s2.collapse(p), [[.5, .5], [.1, .9]])
        with self.assertRaises(ValueError):
            s2.target_labels([0, -1], 'three_type')

    def test_candidates_use_the_planned_inputs(self):
        frame = synthetic_frame()
        cols = {name: s2.build(name, frame, 100, {})[1] for name in s2.BASES}
        self.assertEqual(set(cols['enhancement']), set(enh.FEATURES))
        self.assertEqual(set(cols['clinical_tumor_enhancement']),
                         set(s2.CLINICAL_COLUMNS) | {f'tf_f{i}' for i in range(4)} | set(enh.FEATURES))
        self.assertTrue(all(c.startswith('unest_') for c in cols['unest_pca']))
        pca = s2.build('unest_pca', frame, 100, {})[0].named_steps['prep'].named_steps['pca']
        self.assertTrue(pca.whiten)
        self.assertEqual(pca.n_components, 20)
        self.assertEqual(s2.AVERAGES['avg_enhancement_unest'], ('enhancement', 'unest_pca'))
        self.assertEqual(s2.AVERAGES['avg_enhancement_cte_unest'],
                         ('enhancement', 'clinical_tumor_enhancement', 'unest_pca'))

    def test_outer_test_labels_are_never_read(self):
        frame = synthetic_frame(signal=True)
        y = frame.subtype.to_numpy(int)
        folds = frame.fold.to_numpy(int)
        p1, _ = s2.nested_predictions(frame, y, folds, 3, FAST, 1)
        shuffled = y.copy()
        test = folds == 2
        shuffled[test] = np.random.default_rng(5).permutation(shuffled[test])
        p2, _ = s2.nested_predictions(frame, shuffled, folds, 3, FAST, 1)
        np.testing.assert_allclose(p1[test], p2[test])

    def test_signal_in_enhancement_is_chosen_and_noise_keeps_clinical(self):
        frame = synthetic_frame(signal=True)
        y = frame.subtype.to_numpy(int)
        _, log = s2.nested_predictions(frame, y, frame.fold.to_numpy(int), 3, FAST, 1)
        self.assertTrue(all(row['chosen'] != 'clinical' for row in log))
        noise = synthetic_frame(seed=3)
        _, log = s2.nested_predictions(noise, noise.subtype.to_numpy(int), noise.fold.to_numpy(int), 3,
                                       {**FAST, 'min_auroc_gain': 1.0}, 1)
        self.assertTrue(all(row['chosen'] == 'clinical' for row in log))

    def test_paired_bootstrap_of_identical_models_is_zero(self):
        rng = np.random.default_rng(0)
        y = np.repeat([0, 1, 2], 20)
        p = rng.dirichlet([1, 1, 1], 60)
        result = s2.paired(y, p, p, 50, 1)
        for metric in s2.METRICS:
            self.assertEqual(result[metric]['difference'], 0)
            self.assertEqual((result[metric]['lower'], result[metric]['upper']), (0, 0))

    def test_output_directory_must_be_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                s2.output_directory({'output_dir': f'{tmp}/improved/sub'}, [f'{tmp}/improved'])
            self.assertEqual(s2.output_directory({'output_dir': f'{tmp}/new'}, [f'{tmp}/improved']),
                             Path(f'{tmp}/new').resolve())

    def test_config_matches_the_plan(self):
        config = json.loads(Path('configs/subtype_02.yaml').read_text())
        self.assertEqual(config['output_dir'], 'outputs/subtype_02')
        self.assertEqual(config['models'], {'C': 0.1, 'pca_components': 20, 'inner_folds': 5, 'inner_repeats': 3,
                                            'min_auroc_gain': 0.02})
        self.assertEqual(len(config['repeat_split_seeds']), 5)
        self.assertNotIn(2026, config['repeat_split_seeds'])
        e = config['enhancement']
        self.assertEqual((e['spacing_mm'], e['cortex_depth_mm'], e['tumor_exclusion_mm'], e['min_cortex_voxels'],
                          e['nondark_hu'], e['top_fraction']), (1.0, 5, 5, 500, 30, 0.1))


def tree_digest(root: Path) -> dict:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*'))
            if p.is_file()}


class RunTests(unittest.TestCase):
    def test_end_to_end_writes_only_its_own_outputs(self):
        frame = synthetic_frame(n=90, signal=True)
        rng = np.random.default_rng(1)
        for task in ('grade', 'necrosis', 'stage'):
            frame[task] = rng.integers(0, 2, len(frame))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            original_out, improved_out = tmp / 'original', tmp / 'improved'
            original_out.mkdir()
            improved_out.mkdir()
            from src.updated_data import balanced_folds
            frame['fold'] = balanced_folds(frame, 5, 7)
            frame.drop(columns=[c for c in frame if c.startswith(('enh_', 'tf_', 'unest_')) or c == 'cortex_hu']) \
                .to_csv(original_out / 'dataset_manifest.csv', index=False)
            (improved_out / 'marker.txt').write_text('unchanged')
            before = tree_digest(tmp)
            enhancement = frame[['patient_id', *enh.FEATURES]].assign(cortex_source=enh.CORTEX, cortex_voxels=900,
                                                                      tumor_voxels=500, nondark_voxels=400)
            enhancement.loc[0, 'cortex_source'] = enh.FALLBACK
            tumor = frame.set_index('patient_id')[[f'tf_f{i}' for i in range(4)]].rename(columns=lambda c: c[3:])
            unest = frame.set_index('patient_id')[[f'unest_{i}' for i in range(30)]]
            ids = sorted(frame.patient_id)
            y = frame.set_index('patient_id').loc[ids, 'subtype'].to_numpy(int)
            references = {name: (ids, y, rng.dirichlet([1, 1, 1], len(ids))) for name in
                          ('resnet18', 'unest_frozen', 'clinical_only', 'improved_01')}
            config = {'output_dir': str(tmp / 'subtype_02'), 'seed': 2026, 'bootstrap_samples': 30,
                      'models': FAST, 'repeat_split_seeds': [11, 12]}
            original = {'output_dir': str(original_out), 'seed': 7, 'training': {'folds': 5},
                        'preprocessing': {'tumor_label': 2}}
            summary = s2.run(config, original, {'output_dir': str(improved_out)}, enhancement=enhancement,
                             tumor=tumor, unest=unest, references=references)
            after = tree_digest(tmp)
            self.assertEqual({k: v for k, v in after.items() if not k.startswith('subtype_02')}, before)
            out = tmp / 'subtype_02'
            for name in ('report.md', 'summary.json', 'model_selection.csv', 'oof_predictions.json',
                         'repeated_splits.csv'):
                self.assertTrue((out / name).exists(), name)
            self.assertTrue(summary['original_folds_reproduced'])
            self.assertEqual(summary['fallback_patients'], [frame.patient_id[0]])
            self.assertEqual(len(pd.read_csv(out / 'repeated_splits.csv')), 4)
            report = (out / 'report.md').read_text()
            self.assertIn('planned after seeing the first subtype results on these same', report)
            self.assertIn('taken from their three-type probabilities', report)
            for name in ('unest_frozen (original)', 'improved_01 (ours, previous round)', 'Confusion matrix'):
                self.assertIn(name, report)
            oof = json.loads((out / 'oof_predictions.json').read_text())
            self.assertEqual(oof['patient_ids'], ids)
            np.testing.assert_allclose(np.asarray(oof['probabilities']['three_type']).sum(1), 1)

    def test_mismatched_reference_patients_are_refused(self):
        frame = synthetic_frame(n=60)
        for task in ('grade', 'necrosis', 'stage'):
            frame[task] = 0
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'o').mkdir()
            frame.to_csv(tmp / 'o' / 'dataset_manifest.csv', index=False)
            ids = sorted(frame.patient_id)
            bad = {'unest_frozen': (ids[::-1], frame.subtype.to_numpy(), np.full((60, 3), 1 / 3))}
            enhancement = frame[['patient_id', *enh.FEATURES]].assign(cortex_source=enh.CORTEX)
            with self.assertRaisesRegex(ValueError, 'different patients'):
                s2.run({'output_dir': str(tmp / 'n'), 'repeat_split_seeds': [1]},
                       {'output_dir': str(tmp / 'o'), 'seed': 1, 'training': {'folds': 5},
                        'preprocessing': {'tumor_label': 2}}, {'output_dir': str(tmp / 'i')},
                       enhancement=enhancement, tumor=frame.set_index('patient_id')[['tf_f0']].rename(columns=lambda c: c[3:]),
                       unest=frame.set_index('patient_id')[[f'unest_{i}' for i in range(30)]], references=bad)


if __name__ == '__main__':
    unittest.main()
