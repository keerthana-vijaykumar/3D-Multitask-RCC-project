"""Invariant tests for leakage, geometry, splitting, losses and checkpoint inference."""
import tempfile
import unittest
import json
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import torch
from src.clinical_features import TARGETS, NUMERIC, CATEGORICAL, make_transformer, audit
from src.patient_matching import canonical_id
from src.series_finder import phase,discover
from src.splits import make_folds, LABELS
from src.preprocessing import preprocess,align_mask
from src.augmentation import augment
from src.models import RenalModel
from src.metrics import classification_metrics,bootstrap
from src.qc import check_pair
from src.config import load_config
from src.utils import seed_all
from src.reporting import generate_report

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.config=load_config()
        torch.set_num_threads(2)

    def test_id_and_phase(self):
        self.assertEqual(canonical_id('case_00003'),'KiTS-00003')
        self.assertEqual(canonical_id('KITS-3'),'KiTS-00003')
        self.assertEqual(phase('arterial'),'arterial')
        self.assertEqual(phase('arterial delayed'),'ambiguous')
        self.assertEqual(phase('noncontrast'),'other')
        with self.assertRaises(ValueError): canonical_id('3')

    def test_corrupt_dicom_is_inventoried(self):
        with tempfile.TemporaryDirectory() as temporary:
            series=Path(temporary)/'bad_series'; series.mkdir()
            (series/'1.dcm').write_bytes(b'corrupt data')
            found=discover(Path(temporary))
            self.assertEqual(len(found),1)
            self.assertEqual(found[0]['phase'],'unreadable')
            self.assertTrue(found[0]['error'])

    def test_report_discovers_completed_comparison(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            summary={'total_clinical_patients':20,'total_imaging_patients':20,'failed_qc':0,
                     'modeling_patients':20,'exclusions':{},
                     'columns':{task:{'counts':{'a':10,'b':10}} for task in TARGETS}}
            (root/'dataset_summary.json').write_text(json.dumps(summary))
            location=root/'runs'/'complete'/'comparison'; location.mkdir(parents=True)
            table=pd.DataFrame([{'task':task,'metric':'auroc','single_task':.7,'multitask':.71,
                                 'difference':.01,'ci_lower':-.03,'ci_upper':.04,'valid_bootstraps':1000,'n':20}
                                for task in TARGETS])
            table.to_csv(location/'model_comparison.csv',index=False)
            config={'output_dir':str(root)}
            text=generate_report(config).read_text()
            self.assertNotIn('have not been completed',text)
            self.assertIn('interval includes zero',text)
            self.assertIn('| pathology_t_stage | auroc |',text)
            second=root/'runs'/'other'/'comparison'; second.mkdir(parents=True)
            table.to_csv(second/'model_comparison.csv',index=False)
            with self.assertRaisesRegex(ValueError,'Multiple completed'):
                generate_report(config)
            # Selecting one run explicitly remains valid when several runs exist.
            generate_report(config,location/'model_comparison.csv')

    def test_report_rejects_missing_explicit_comparison(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(FileNotFoundError):
                generate_report({'output_dir':temporary},Path(temporary)/'missing.csv')

    def test_split_reproducibility_disjoint_and_rare_labels(self):
        frame=pd.DataFrame({'patient_id':[f'KiTS-{i:05}' for i in range(35)],'final_eligibility':True,
                            'stage_label':['1a']*20+['3']*15,'subtype_label':['rare']+['clear']*34,
                            'necrosis_label':['true','false']*17+['false']})
        first=make_folds(frame,5,2026); second=make_folds(frame.sample(frac=1),5,2026)
        self.assertEqual(first.fold.tolist(),second.fold.tolist())
        self.assertTrue(first.patient_id.is_unique)
        self.assertEqual(first.subtype_label.eq('rare').sum(),1)
        self.assertLessEqual(first.fold.value_counts().max()-first.fold.value_counts().min(),1)
        for fold in range(5):
            train=set(first.loc[~first.fold.isin([fold,(fold+1)%5]),'patient_id'])
            test=set(first.loc[first.fold==fold,'patient_id'])
            val=set(first.loc[first.fold==(fold+1)%5,'patient_id'])
            self.assertFalse(train & test or train & val or test & val)

    def test_transformer_training_only_and_audit(self):
        frame=pd.DataFrame({'age_at_nephrectomy':[40.,60.],'body_mass_index':[20.,30.],
                            'radiographic_size':[2.,4.],'gender':['male','female']})
        transformer=make_transformer().fit(frame)
        means=transformer.named_transformers_['numeric'].named_steps['scale'].mean_.copy()
        other=frame.copy(); other['age_at_nephrectomy']=1000; other['gender']='unseen'
        transformer.transform(other)
        np.testing.assert_array_equal(means,transformer.named_transformers_['numeric'].named_steps['scale'].mean_)
        with tempfile.TemporaryDirectory() as temp:
            audited=audit(pd.DataFrame(columns=[*frame,*TARGETS,'malignant','pathologic_size','tumor_isup_grade','patient_id']),Path(temp)/'audit.csv')
        included=set(audited.loc[audited.classification=='INCLUDED_PREOPERATIVE_FEATURE','column'])
        self.assertEqual(included,set(NUMERIC+CATEGORICAL))
        self.assertFalse(included & set(TARGETS))

    def test_qc_geometry_and_nearest_neighbor(self):
        image=np.full((20,20,20),-1000,dtype=np.float32); image[2:18,2:18,:]=30
        mask=np.zeros(image.shape,np.uint8); mask[7:12,7:12,7:12]=2
        ct=nib.Nifti1Image(image,np.diag([2.,2.,2.,1.])); seg=nib.Nifti1Image(mask,ct.affine)
        result=check_pair(ct,seg,self.config); self.assertAlmostEqual(result['tumor_ml'],1.)
        bad=nib.Nifti1Image(mask,np.diag([3.,2.,2.,1.]))
        with self.assertRaisesRegex(ValueError,'GEOMETRY_MISMATCH'): check_pair(ct,bad,self.config)
        aligned=align_mask(ct,bad)
        self.assertTrue(set(np.unique(aligned.get_fdata())) <= {0,2})
        config=dict(self.config['preprocessing']); config['roi_shape']=[16,16,16]
        volume=preprocess(ct,seg,config)
        self.assertEqual(volume.shape,(2,16,16,16)); self.assertTrue(np.isfinite(volume).all())
        self.assertTrue(set(np.unique(volume[1])) <= {0.,1.})
        seed_all(2026); augmented=augment(torch.from_numpy(volume))
        self.assertTrue(set(augmented[1].unique().tolist()) <= {0.,1.})
        empty=nib.Nifti1Image(np.zeros_like(mask),ct.affine)
        with self.assertRaisesRegex(ValueError,'EMPTY_SEGMENTATION'): check_pair(ct,empty,self.config)

    def test_forward_backward_and_ablation_heads(self):
        for ablation in ['multimodal','imaging_only','clinical_only','ct_only','tumor_roi']:
            model=RenalModel(5,{t:3 for t in TARGETS},4,ablation=ablation)
            outputs=model(torch.rand(2,2,16,16,16),torch.rand(2,5))
            loss=sum(v.square().mean() for v in outputs.values()); loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(set(outputs),set(TARGETS))
        single=RenalModel(5,{t:3 for t in TARGETS},4,tasks=[TARGETS[0]])
        self.assertEqual(list(single.heads),[TARGETS[0]])

    def test_undefined_metrics_and_paired_bootstrap(self):
        y=np.array([0,0,1,1]); p=np.array([[.9,.1,0],[.8,.2,0],[.1,.9,0],[.2,.8,0]])
        result=classification_metrics(y,p,['a','b','absent'])
        self.assertIsNone(result['per_class']['absent']['auroc'])
        self.assertEqual(result['auroc_classes_defined'],2)
        ci=bootstrap(y,p,p,samples=30)
        self.assertEqual(ci['accuracy']['lower'],0.)
        self.assertEqual(ci['auroc']['upper'],0.)

if __name__=='__main__': unittest.main()
