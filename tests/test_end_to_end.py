"""Small synthetic experiment exercises training, resume, inference and paired OOF comparison."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from src.config import load_config
from src.clinical_features import TARGETS
from src.splits import LABELS
from src.trainer import sanity_check,train_fold
from src.inference import infer
from src.comparison import compare
from src.utils import write_json,fingerprint

class ExperimentTest(unittest.TestCase):
    def test_complete_small_experiment(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); output=root/'outputs'; output.mkdir(); logs=root/'logs'; logs.mkdir()
            config=copy.deepcopy(load_config()); config.update(output_dir=str(output),log_dir=str(logs),clinical_path=str(root/'clinical.csv'))
            config['preprocessing'].update(roi_shape=[16,16,16],spacing=[2,2,2],margin_mm=[2,2,2])
            config['training'].update(folds=3,epochs=1,batch_size=2,base_channels=4,workers=0,tensorboard=False,
                                      sanity_steps=20,sanity_max_loss_ratio=.95,bootstrap_samples=10)
            clinical=[]; manifest=[]
            for i in range(18):
                pid=f'KiTS-{i:05d}'
                image=np.full((16,16,16),-1000,np.float32); image[2:14,2:14,:]=40+i
                mask=np.zeros(image.shape,np.uint8); mask[6:10,6:10,6:10]=2
                ctpath=root/f'{pid}_ct.nii.gz'; maskpath=root/f'{pid}_seg.nii.gz'
                nib.save(nib.Nifti1Image(image,np.diag([2.,2.,2.,1.])),ctpath)
                nib.save(nib.Nifti1Image(mask,np.diag([2.,2.,2.,1.])),maskpath)
                labels=['1a' if i%2 else '3','clear' if i%2 else 'papillary','true' if i%2 else 'false']
                clinical.append(dict(patient_id=pid,age_at_nephrectomy=40+i,gender='male' if i%2 else 'female',
                                     body_mass_index=25.,radiographic_size=3.,**dict(zip(TARGETS,labels))))
                manifest.append(dict(patient_id=pid,arterial_path=str(ctpath),segmentation_path=str(maskpath),
                                     final_eligibility=True,**dict(zip(LABELS,labels))))
            pd.DataFrame(clinical).to_csv(config['clinical_path'],index=False)
            pd.DataFrame(manifest).to_csv(output/'dataset_manifest.csv',index=False)
            write_json(output/'qc_provenance.json',{'partial':False,'clinical_sha256':fingerprint(config['clinical_path']),'config':config})
            report=sanity_check(config); self.assertTrue(report['passed'])
            for tasks in [TARGETS,*[[t] for t in TARGETS]]:
                for fold in range(3):
                    directory=train_fold(config,fold,tasks,run_id='synthetic')
            checkpoint=output/'runs/synthetic/multitask/fold_0/best_model.pt'
            result=infer(manifest[0]['arterial_path'],manifest[0]['segmentation_path'],clinical[0],str(checkpoint))
            self.assertEqual(set(result),set(TARGETS))
            for values in result.values():
                self.assertAlmostEqual(sum(values['probabilities'].values()),1.,places=5)
            config_before=copy.deepcopy(config)
            resumed=train_fold(config,0,TARGETS,resume=str(checkpoint.parent/'last_model.pt'))
            self.assertEqual(resumed,checkpoint.parent)
            rows=compare(output/'runs/synthetic',output/'runs/synthetic',output/'comparison',3,10)
            self.assertEqual(len(rows),18)
            self.assertEqual(config,config_before)

if __name__=='__main__': unittest.main()
