"""Binary subtype round 04: only the subtype head changes, classes are restored, features are checked, metrics."""
import copy, hashlib, json, tempfile, unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src import binary_subtype04 as b4
from src.updated_data import CLASSES, TASKS, clinical_labels
from src.updated_models import FourTaskModel, training_class_weights
from src.utils import fingerprint
from tests.synthetic_clinical import REAL_CLINICAL_PATH, write_synthetic_clinical


class ClassSwitchTests(unittest.TestCase):
    def test_only_the_subtype_head_changes_and_classes_are_restored(self):
        torch.manual_seed(0)
        before = FourTaskModel('clinical_only', 7)
        with b4.binary_subtype_classes():
            self.assertEqual(CLASSES['subtype'], b4.BINARY)
            torch.manual_seed(0)
            inside = FourTaskModel('clinical_only', 7)
            weights = training_class_weights(np.array([[0, 0, 1, 1], [1, 1, 0, 0], [1, -1, 0, 1]]))
        self.assertEqual(CLASSES['subtype'], b4.THREE)
        self.assertEqual(inside.heads['subtype'].out_features, 2)
        self.assertEqual(before.heads['subtype'].out_features, 3)
        for task in ('grade', 'necrosis', 'stage'):
            self.assertEqual(inside.heads[task].out_features, before.heads[task].out_features)
        shapes = lambda m: {k: v.shape for k, v in m.state_dict().items() if not k.startswith('heads.subtype')}
        self.assertEqual(shapes(inside), shapes(before))
        self.assertEqual(len(weights['subtype']), 2)

    def test_classes_restored_after_an_error(self):
        with self.assertRaises(KeyError):
            with b4.binary_subtype_classes():
                raise KeyError('boom')
        self.assertEqual(CLASSES['subtype'], b4.THREE)

    def test_binary_records_keeps_everyone(self):
        records = pd.DataFrame({'patient_id': list('abcd'), 'subtype': [0, 1, 2, 0], 'grade': [1, -1, 0, 0]})
        out = b4.binary_records(records)
        self.assertEqual(out.subtype.tolist(), [0, 1, 1, 0])
        self.assertEqual(records.subtype.tolist(), [0, 1, 2, 0])
        self.assertEqual(out.grade.tolist(), [1, -1, 0, 0])
        with self.assertRaises(ValueError):
            b4.binary_records(records.assign(subtype=[0, -1, 1, 2]))

    def test_training_config_differs_only_in_output_location(self):
        original = json.loads(Path('configs/updated_four_task.yaml').read_text())
        settings = json.loads(Path('configs/binary_subtype_04.yaml').read_text())
        config = b4.training_config(original, settings)
        changed = {k for k in set(config) | set(original) if config.get(k) != original.get(k)}
        self.assertEqual(changed, {'output_dir', 'run_id'})
        self.assertEqual(settings['output_dir'], 'outputs/binary_subtype_04')
        self.assertEqual(sorted(settings['models']), ['clinical_only', 'resnet18', 'unest_frozen'])


class FeatureReuseTests(unittest.TestCase):
    def make(self, tmp: Path):
        bundle = tmp / 'bundle' / 'models'
        bundle.mkdir(parents=True)
        (bundle / 'model.pt').write_bytes(b'weights')
        original = {'output_dir': str(tmp / 'orig'), 'bundle': str(tmp / 'bundle'), 'preprocessing': {'spacing': [2, 2, 2]},
                    'train_views': 3, 'seed': 2026}
        out = Path(original['output_dir'])
        out.mkdir()
        matrix = np.arange(2 * 4 * 2 * 3, dtype=np.float32).reshape(2, 4, 2, 3)
        np.save(out / 'frozen_features.npy', matrix)
        sha = fingerprint(bundle / 'model.pt')
        (out / 'checkpoint_load_audit.json').write_text(json.dumps({'checkpoint_sha256': sha}))
        schema = {'checkpoint_sha256': sha, 'preprocessing': original['preprocessing'], 'views': 3, 'seed': 2026,
                  'pooling_source': fingerprint('src/updated_models.py'), 'augment_source': fingerprint('src/updated_data.py')}
        manifest = {'schema': schema, 'patient_ids': ['A', 'B'], 'shape': list(matrix.shape),
                    'matrix_sha256': hashlib.sha256(matrix.tobytes()).hexdigest()}
        (out / 'feature_manifest.json').write_text(json.dumps(manifest))
        return original, pd.DataFrame({'patient_id': ['A', 'B']}), matrix

    def test_matching_features_are_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            original, records, matrix = self.make(Path(tmp))
            reused, info = b4.saved_unest_features(original, records)
            np.testing.assert_array_equal(reused, matrix)
            self.assertTrue(info['reused'])

    def test_any_mismatch_is_refused(self):
        changes = {'checkpoint': lambda o, d: (Path(o['bundle']) / 'models' / 'model.pt').write_bytes(b'other'),
                   'seed': lambda o, d: o.update(seed=1),
                   'matrix': lambda o, d: np.save(Path(o['output_dir']) / 'frozen_features.npy', np.zeros((2, 4, 2, 3), np.float32))}
        for name, change in changes.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                original, records, _ = self.make(Path(tmp))
                change(original, records)
                with self.assertRaisesRegex(ValueError, 'cannot be reused'):
                    b4.saved_unest_features(original, records)
            with tempfile.TemporaryDirectory() as tmp:
                original, records, _ = self.make(Path(tmp))
                with self.assertRaisesRegex(ValueError, 'cannot be reused'):
                    b4.saved_unest_features(original, records.iloc[::-1])

    def test_output_must_be_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                b4.check_separate(Path(tmp) / 'orig' / 'x', [Path(tmp) / 'orig'])


class MetricTests(unittest.TestCase):
    def test_known_binary_scores(self):
        y = np.array([0, 0, 0, 1, 1])
        p = np.array([[.9, .1], [.6, .4], [.3, .7], [.2, .8], [.7, .3]])
        s = b4.binary_scores(y, p)
        self.assertAlmostEqual(s['recall_0'], 2 / 3)
        self.assertAlmostEqual(s['recall_1'], 1 / 2)
        self.assertAlmostEqual(s['balanced_accuracy'], (2 / 3 + 1 / 2) / 2)
        self.assertAlmostEqual(s['macro_f1'], (2 / 3 + 1 / 2) / 2)  # precision equals recall for both classes here
        self.assertAlmostEqual(s['auroc'], 4 / 6)

    def test_collapse_and_paired_identity(self):
        np.testing.assert_allclose(b4.collapse([[.5, .3, .2]]), [[.5, .5]])
        rng = np.random.default_rng(0)
        y = np.repeat([0, 1], [30, 10])
        p = rng.dirichlet([1, 1], 40)
        c = b4.compare(y, p, p, 40, 1)
        for m in b4.METRICS:
            self.assertEqual(c[m]['difference'], 0)
            self.assertEqual((c[m]['difference_ci']['lower'], c[m]['difference_ci']['upper']), (0, 0))

    def test_evaluate_and_report(self):
        rng = np.random.default_rng(2)
        ids = [f'KiTS-{i:05d}' for i in range(40)]
        three = np.repeat([0, 1, 2], [28, 6, 6])
        records = pd.DataFrame({'patient_id': ids, 'subtype': three})
        other = rng.integers(0, 2, (40, 3))
        other[0, 0] = -1
        labels3 = np.column_stack([three, other])
        labels2 = np.column_stack([(three > 0).astype(int), other])
        prob = lambda k: rng.dirichlet(np.ones(k), 40)
        new = {'resnet18': (ids, labels2, {'subtype': prob(2), 'grade': prob(2), 'necrosis': prob(2), 'stage': prob(2)})}
        originals = {'resnet18': (ids, labels3, {'subtype': prob(3), 'grade': prob(2), 'necrosis': prob(2), 'stage': prob(2)})}
        summary = b4.evaluate(records, new, originals, (ids, (three > 0).astype(int), prob(2)), 30, 1)
        self.assertEqual((summary['clear_cell'], summary['other']), (28, 12))
        self.assertEqual(summary['other_tasks']['resnet18']['grade']['valid_n'], 39)
        text = b4.report(summary, {'fold_runs': 5, 'features': {'reused': True, 'checks': 'x'}, 'bootstrap_samples': 30,
                                   'training_rows': [['resnet18', 0, 10, '0.500']]})
        for part in ('## 1.', '## 2.', '## 3.', 'recall other', 'subtype_02', 'planned after seeing earlier results'):
            self.assertIn(part, text)
        with self.assertRaisesRegex(ValueError, 'subtype_02'):
            b4.evaluate(records, new, originals, (ids[::-1], (three > 0).astype(int), prob(2)), 30, 1)


class TrainingTests(unittest.TestCase):
    def test_tiny_training_uses_binary_head_and_writes_only_its_output(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            original = json.loads(Path('configs/updated_four_task.yaml').read_text())
            if not Path(REAL_CLINICAL_PATH).exists():
                original['clinical_path'] = write_synthetic_clinical(tmp / 'synthetic.csv')
            original['training'].update(folds=3, epochs=2, patience=2)
            data = clinical_labels(original).query('subtype >= 0')
            d = pd.concat([data.loc[data.subtype == 0].head(10), data.loc[data.subtype > 0].head(8)]) \
                .sort_values('patient_id').reset_index(drop=True)
            d['fold'] = np.arange(len(d)) % 3
            settings = {'output_dir': str(tmp / 'out'), 'run_id': 'r', 'models': ['clinical_only', 'unest_frozen']}
            (tmp / 'out').mkdir()
            d.to_csv(tmp / 'out' / 'splits.csv', index=False)
            features = np.random.default_rng(3).normal(size=(len(d), 4, 2, 1920)).astype(np.float32)
            run = b4.train(settings, original, d, features)
            self.assertEqual(CLASSES['subtype'], b4.THREE)
            oof = b4.collect(run, d, 3, settings['models'], binary=True)
            for model in settings['models']:
                ids, labels, p = oof[model]
                self.assertEqual(p['subtype'].shape, (len(d), 2))
                self.assertEqual(p['grade'].shape, (len(d), 2))
                np.testing.assert_array_equal(labels[:, 0], (d.set_index('patient_id').loc[ids, 'subtype'] > 0).astype(int))
                state = torch.load(run / model / 'primary/multitask/fold_0/best_model.pt', weights_only=False)
                self.assertEqual(state['classes']['subtype'], b4.BINARY)
                self.assertEqual(tuple(state['model']['heads.subtype.weight'].shape), (2, 128))
                self.assertEqual(state['config']['seed'], original['seed'])
            self.assertEqual(CLASSES['subtype'], b4.THREE)
            self.assertEqual(len(b4.training_rows(run, settings['models'], 3)), 6)


if __name__ == '__main__':
    unittest.main()
