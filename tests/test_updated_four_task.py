"""Regression tests for clinical applicability, leakage and masked optimization."""
import copy,json,tempfile,unittest
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from src.updated_data import clinical_labels,clinical_transformer,balanced_folds,training_volume,background_qc_view,TASKS
from src.updated_models import FourTaskModel,masked_loss,training_class_weights,region_embeddings
from src.updated_train import fit_updated
from src.updated_report import aggregate_updated
from src.updated_data import CLASSES
from tests.synthetic_clinical import REAL_CLINICAL_PATH,SUBTYPE_COUNTS,BENIGN_COUNT,MISSING_NECROSIS_COUNT,write_synthetic_clinical

HAVE_REAL_CLINICAL=Path(REAL_CLINICAL_PATH).exists()

class UpdatedTests(unittest.TestCase):
    """Uses the real clinical CSV when present, otherwise a synthetic fixture."""
    @classmethod
    def setUpClass(cls):
        cls.fixture_dir=tempfile.TemporaryDirectory()
        cls.config=json.loads(Path('configs/updated_four_task.yaml').read_text())
        if not HAVE_REAL_CLINICAL:
            cls.config['clinical_path']=write_synthetic_clinical(Path(cls.fixture_dir.name)/'synthetic_clinical.csv')
    @classmethod
    def tearDownClass(cls):
        cls.fixture_dir.cleanup()
    def setUp(self):
        torch.set_num_threads(2)
        self.config=copy.deepcopy(type(self).config)
        self.data=clinical_labels(self.config)
    def test_label_coding_rules(self):
        """Coding rules hold on whichever clinical table is loaded."""
        benign=self.data.pathology_t_stage.eq('0')
        self.assertTrue(self.data.loc[benign,['stage','necrosis']].eq(-1).all().all())
        self.assertTrue(self.data.loc[self.data.tumor_histologic_subtype.eq('chromophobe'),'grade'].eq(-1).all())
        self.assertFalse(self.data.loc[self.data.subtype<0,'tumor_histologic_subtype'].isin(CLASSES['subtype']).any())
        if not HAVE_REAL_CLINICAL:
            d=self.data.query('subtype >= 0')
            self.assertEqual(d.subtype.value_counts().to_dict(),{i:SUBTYPE_COUNTS[n] for i,n in enumerate(CLASSES['subtype'])})
            self.assertEqual(int(benign.sum()),BENIGN_COUNT)
            self.assertEqual(int(d.necrosis.eq(-1).sum()),MISSING_NECROSIS_COUNT)
    @unittest.skipUnless(HAVE_REAL_CLINICAL,f'real clinical CSV not present ({REAL_CLINICAL_PATH})')
    def test_clinical_applicability_and_counts(self):
        d=self.data.query('subtype >= 0')
        self.assertEqual(len(d),183)
        self.assertEqual(d.subtype.value_counts().to_dict(),{0:143,1:21,2:19})
        self.assertTrue(d.loc[d.subtype==2,'grade'].eq(-1).all())
        self.assertEqual(d.grade.value_counts().to_dict(),{0:113,1:51,-1:19})
        self.assertEqual(d.necrosis.value_counts().to_dict(),{0:137,1:41,-1:5})
        self.assertEqual(d.stage.value_counts().to_dict(),{0:138,1:45})
        benign=self.data.pathology_t_stage.eq('0')
        self.assertEqual(int(benign.sum()),18)
        self.assertTrue(self.data.loc[benign,['stage','necrosis']].eq(-1).all().all())
    def test_transform_is_training_only_and_ischemia_excluded(self):
        train=self.data.head(6).copy();held=self.data.tail(2).copy()
        train.loc[train.index[0],'body_mass_index']=np.nan
        transform=clinical_transformer('primary').fit(train)
        names=list(transform.transformers_[0][2])+list(transform.transformers_[1][2])
        self.assertIn('smoking_history',names);self.assertNotIn('ischemia_minutes',names)
        median=np.nanmedian(train.body_mass_index)
        self.assertAlmostEqual(transform.named_transformers_['numeric'].named_steps['impute'].statistics_[1],median)
        transform.transform(held)
        self.assertIn('ischemia_minutes',clinical_transformer('postoperative_ischemia').transformers[0][2])
    def test_folds_reproducible_disjoint_and_balanced(self):
        d=self.data.query('subtype >= 0').reset_index(drop=True)
        a=balanced_folds(d,5,2026);b=balanced_folds(d,5,2026)
        np.testing.assert_array_equal(a,b)
        self.assertLessEqual(np.bincount(a).max()-np.bincount(a).min(),1)
        for f in range(5):
            self.assertEqual(set(d.loc[a==f,'subtype']),{0,1,2})
            train=set(d.loc[~np.isin(a,[f,(f+1)%5]),'patient_id']);test=set(d.loc[a==f,'patient_id'])
            self.assertFalse(train & test)
    def test_masked_accumulation_matches_full_gradient(self):
        y=torch.tensor([[0,-1,0,1],[1,1,-1,0],[2,0,1,1]])
        logits={t:torch.randn(3,3 if t=='subtype' else 2,requires_grad=True) for t in TASKS}
        weights=training_class_weights(y.numpy());den={t:int((y[:,i]>=0).sum()) for i,t in enumerate(TASKS)};tw=dict.fromkeys(TASKS,1.)
        full,_=masked_loss(logits,y,weights,den,tw)
        micro=sum(masked_loss({t:v[s] for t,v in logits.items()},y[s],weights,den,tw)[0] for s in [slice(0,2),slice(2,3)])
        for a,b in zip(torch.autograd.grad(full,list(logits.values()),retain_graph=True),torch.autograd.grad(micro,list(logits.values()))):torch.testing.assert_close(a,b)
        empty,_=masked_loss(logits,torch.full_like(y,-1),weights,dict.fromkeys(TASKS,0),tw)
        self.assertEqual(float(empty.detach()),0.)
    def test_resnet_heads_and_augmentation(self):
        m=FourTaskModel('resnet18',7,dropout=0);x=torch.zeros(1,2,32,32,32);x[:,1,12:20,12:20,12:20]=1
        outputs=m(x,torch.ones(1,7));sum(v.sum() for v in outputs.values()).backward()
        self.assertEqual([v.shape[1] for v in outputs.values()],[3,2,2,2])
        self.assertEqual(len(m.encoder.layers),8)
        a=training_volume(x[0].numpy(),'KiTS-00000',1,2026);b=training_volume(x[0].numpy(),'KiTS-00000',1,2026)
        torch.testing.assert_close(a,b);self.assertEqual(set(a[1].unique().tolist()),{0.,1.})
    def test_background_exception_does_not_hide_tumor_outliers(self):
        ct=np.zeros((32,32,32),np.float32);mask=np.zeros(ct.shape,np.uint8);mask[10:15,10:15,10:15]=2;ct[0,0,0]=-10240
        view,info=background_qc_view(nib.Nifti1Image(ct,np.eye(4)),nib.Nifti1Image(mask,np.eye(4)))
        self.assertTrue(info['applied']);self.assertEqual(np.asarray(view.dataobj)[0,0,0],-1024)
        ct[11,11,11]=-10240
        with self.assertRaises(ValueError):background_qc_view(nib.Nifti1Image(ct,np.eye(4)),nib.Nifti1Image(mask,np.eye(4)))
    def test_frozen_fit_evaluation_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=copy.deepcopy(self.config);c['output_dir']=tmp;c['training'].update(folds=3,epochs=2,patience=2,bootstrap_samples=2)
            d=self.data.query('subtype >= 0').head(18).reset_index(drop=True);d['fold']=np.arange(len(d))%3
            d.loc[d.index[0],'grade']=-1;d.to_csv(Path(tmp)/'splits.csv',index=False)
            features=np.random.default_rng(3).normal(size=(18,4,2,1920)).astype(np.float32)
            run=Path(tmp)/'run'
            fit_updated(d,features,c,run,'unest_frozen','primary',TASKS,0)
            directory=run/'unest_frozen/primary/multitask/fold_0'
            self.assertTrue(json.loads((directory/'completion.json').read_text())['complete'])
            metrics=json.loads((directory/'test/metrics.json').read_text());self.assertEqual(metrics['grade']['valid_n'],int(((d.fold==0)&(d.grade>=0)).sum()))
            before=(directory/'training_metrics.csv').read_bytes()
            fit_updated(d,features,c,run,'unest_frozen','primary',TASKS,0,resume=True)
            self.assertEqual(before,(directory/'training_metrics.csv').read_bytes())
    def test_oof_requires_complete_folds_and_exact_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);d=self.data.query('subtype >= 0').head(9).reset_index(drop=True);d['fold']=np.arange(9)%3
            self.assertIsNone(aggregate_updated(root,d,3))
            for fold in range(3):
                path=root/f'fold_{fold}';(path/'test').mkdir(parents=True)
                split=d.assign(partition=np.where(d.fold==fold,'test','train'));split.to_csv(path/'splits.csv',index=False)
                held=d.loc[d.fold==fold]
                payload={'patient_ids':held.patient_id.tolist(),'labels':held[TASKS].to_numpy(int).tolist(),
                    'probabilities':{t:np.full((len(held),len(CLASSES[t])),1/len(CLASSES[t])).tolist() for t in TASKS},'classes':CLASSES,'tasks':TASKS}
                (path/'test/predictions.json').write_text(json.dumps(payload));(path/'completion.json').write_text('{"complete":true}')
            result=aggregate_updated(root,d,3);self.assertEqual(len(result[0]),9)
            changed=d.copy();changed.loc[0,'grade']=1-int(d.loc[0,'grade'])
            with self.assertRaisesRegex(ValueError,'labels differ'):aggregate_updated(root,changed,3)

if __name__=='__main__':unittest.main()
