"""Check loss normalization, region preservation, train-only transforms and head resume."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.clinical_features import TARGETS
from src.frozen_features import regional_pool,encode
from src.frozen_probe import probe_loss,fit_fold
from src.splits import LABELS

class FrozenProbeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_fixed_loss_keeps_same_class_weight(self):
        labels=torch.zeros((2,3),dtype=torch.long)
        logits=torch.tensor([[0.,0.],[0.,0.]],requires_grad=True)
        weights={TARGETS[0]:torch.tensor([10.,1.])}
        normalizers={TARGETS[0]:torch.tensor(1.)}
        old,_=probe_loss({TARGETS[0]:logits},labels,weights,normalizers,'microbatch_mean',[1,1,1])
        fixed,_=probe_loss({TARGETS[0]:logits},labels,weights,normalizers,'fixed_mean',[1,1,1])
        self.assertAlmostEqual(float(fixed.detach()),10*float(old.detach()),places=5)
        old_gradient=torch.autograd.grad(old,logits,retain_graph=True)[0]
        fixed_gradient=torch.autograd.grad(fixed,logits)[0]
        torch.testing.assert_close(fixed_gradient,old_gradient*10)

    def test_fixed_gradient_matches_full_batch_with_partial_microbatch(self):
        y=torch.zeros((3,3),dtype=torch.long); y[-1,0]=1
        weights={TARGETS[0]:torch.tensor([2.,.5])}; norms={TARGETS[0]:torch.tensor(1.5)}
        logits=torch.randn(3,2,requires_grad=True)
        full,_=probe_loss({TARGETS[0]:logits},y,weights,norms,'fixed_mean',[1,1,1])
        combined=0
        for indexes in [slice(0,2),slice(2,3)]:
            micro,_=probe_loss({TARGETS[0]:logits[indexes]},y[indexes],weights,norms,'fixed_mean',[1,1,1])
            combined=combined+micro*len(y[indexes])/len(y)
        torch.testing.assert_close(torch.autograd.grad(full,logits,retain_graph=True)[0],torch.autograd.grad(combined,logits)[0])

    def test_fractional_pool_retains_single_voxel_tumor(self):
        image=torch.ones(1,2,8,8,8); image[:,1]=0
        image[:,1,2:6,2:6,2:6]=.5; image[:,1,3,3,3]=1
        features=torch.full((1,4,2,2,2),3.)
        pooled=regional_pool(features,image)
        self.assertEqual(pooled.shape,(1,12))
        torch.testing.assert_close(pooled,torch.full((1,12),3.))
        image[:,1]=0
        with self.assertRaisesRegex(ValueError,'Empty tumor'):
            regional_pool(features,image)

    def test_encoder_is_eval_and_features_have_no_gradient(self):
        class Fake(nn.Module):
            def __init__(self):
                super().__init__(); self.scale=nn.Parameter(torch.ones(1)); self.dropout=nn.Dropout3d(.9)
            def forward(self,x):
                feature=self.dropout(x)*self.scale
                return feature,[feature,feature]
        encoder=Fake(); image=torch.ones(1,2,8,8,8); image[:,1]=0
        image[:,1,2:6,2:6,2:6]=.5; image[:,1,3,3,3]=1
        features=encode(encoder,image)
        self.assertFalse(encoder.training); self.assertFalse(features.requires_grad)
        torch.testing.assert_close(features,torch.ones((1,6)))

    def test_fold_training_and_resume_fit_statistics_only_to_train(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); cohort=root/'cohort'; cohort.mkdir(); run=root/'run'; run.mkdir()
            records=[]; clinical=[]
            for i in range(18):
                pid=f'KiTS-{i:05d}'; label='a' if i%2 else 'b'
                records.append(dict(patient_id=pid,fold=i%3,**dict(zip(LABELS,[label]*3))))
                clinical.append(dict(patient_id=pid,age_at_nephrectomy=30+i,body_mass_index=25.,radiographic_size=3.,gender='male' if i%2 else 'female'))
            data=pd.DataFrame(records); data.to_csv(cohort/'splits.csv',index=False)
            features=np.random.default_rng(1).normal(size=(18,6)).astype('float32')
            clinical=pd.DataFrame(clinical).set_index('patient_id')
            config={'seed':1,'cohort_dir':str(cohort),'training':{'folds':3,'dropout':.2,'learning_rate':.001,'weight_decay':.0001,
                'epochs':2,'patience':12,'batch_size':2,'accumulation_steps':2,'task_weights':[1.,1.,1.]}}
            classes={t:['a','b'] for t in TARGETS}
            fit_fold(features,data,clinical,classes,config,run,'fixed_mean',0,TARGETS,'test-feature-hash')
            directory=run/'fixed_mean/multitask/fold_0'
            state=torch.load(directory/'last_model.pt',weights_only=False)
            train=data.fold==2
            np.testing.assert_allclose(state['feature_scaler'].mean_,features[train].mean(axis=0),rtol=1e-5,atol=1e-7)
            expected_age=clinical.loc[data.loc[train,'patient_id'],'age_at_nephrectomy'].mean()
            self.assertEqual(state['clinical_transformer'].named_transformers_['numeric'].named_steps['scale'].mean_[0],expected_age)
            last=(directory/'last_model.pt').read_bytes()
            # A completed fold can be resumed without repeating optimization.
            fit_fold(features,data,clinical,classes,config,run,'fixed_mean',0,TARGETS,'test-feature-hash',True)
            self.assertEqual(last,(directory/'last_model.pt').read_bytes())
            with self.assertRaisesRegex(ValueError,'fingerprint mismatch'):
                fit_fold(features,data,clinical,classes,config,run,'fixed_mean',0,TARGETS,'different-hash',True)

if __name__=='__main__':
    unittest.main()
