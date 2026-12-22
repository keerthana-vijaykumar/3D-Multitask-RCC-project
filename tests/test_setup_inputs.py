"""Fresh-clone input setup, plus the GPU determinism and resume fixes."""
import contextlib,io,json,tempfile,unittest
from pathlib import Path
from unittest import mock
import pandas as pd
import torch
from pydicom.dataset import Dataset,FileMetaDataset
from pydicom.uid import CTImageStorage,ExplicitVRLittleEndian,generate_uid
from scripts import setup_inputs
from scripts.setup_inputs import SetupStop,setup
from src.patient_matching import canonical_id
from src.updated_train import restore_cuda_rng
from src.utils import seed_all
from tests.synthetic_clinical import synthetic_clinical_frame

CONFIG=json.loads(Path('configs/updated_four_task.yaml').read_text())
SELECTED=60 # RCC patients in the synthetic table

def write_dicom(folder,description,modality='CT'):
    folder.mkdir(parents=True);d=Dataset();d.file_meta=FileMetaDataset()
    d.file_meta.TransferSyntaxUID=ExplicitVRLittleEndian
    d.file_meta.MediaStorageSOPClassUID=d.SOPClassUID=CTImageStorage
    d.file_meta.MediaStorageSOPInstanceUID=d.SOPInstanceUID=generate_uid()
    d.SeriesInstanceUID=generate_uid();d.SeriesDescription=description;d.Modality=modality
    d.save_as(folder/'1.dcm',enforce_file_format=True)

class SetupTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)/'project';self.root.mkdir()
        frame=synthetic_clinical_frame();self.frame=frame
        rcc=frame.tumor_histologic_subtype.isin(['clear_cell_rcc','papillary','chromophobe'])
        self.patients=sorted(canonical_id(p) for p in frame.patient_id[rcc])
        self.manifest=self.root/CONFIG['previous_manifest'];self.clinical=self.root/CONFIG['clinical_path']
        # No test may touch the network.
        patcher=mock.patch.object(setup_inputs,'fetch',side_effect=self.fake_fetch);self.fetch=patcher.start();self.addCleanup(patcher.stop)
    @staticmethod
    def fake_fetch(url,path):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text('[]')
    def csv(self,path='kits_updated.csv',frame=None):
        path=self.root/path;path.parent.mkdir(parents=True,exist_ok=True);(self.frame if frame is None else frame).to_csv(path,index=False)
    def nifti(self,pid,base='data/kits19'):
        folder=self.root/base/('case_'+pid[5:]);folder.mkdir(parents=True)
        for name in ['imaging.nii.gz','segmentation.nii.gz']:(folder/name).write_bytes(b'x')
    def dicom(self,pid,base='data/manifest-1/C4KC-KiTS'):
        study=self.root/base/pid/'study'
        write_dicom(study/'1','arterial');write_dicom(study/'2','late');write_dicom(study/'3','Segmentation','SEG')
    def run_setup(self,expected=SELECTED):
        self.output=io.StringIO()
        with contextlib.redirect_stdout(self.output):return setup(self.root,CONFIG,expected)
    def backups(self):return list(self.manifest.parent.glob('*.backup-*'))

    def test_nifti_fresh_clone_and_rerun(self):
        self.csv()
        for p in self.patients:self.nifti(p)
        self.assertEqual(self.run_setup(),SELECTED)
        self.assertIn(f'Scans found: {SELECTED} of {SELECTED}',self.output.getvalue())
        self.assertTrue(self.clinical.exists());self.assertEqual(self.fetch.call_args.args[0],setup_inputs.KITS_JSON_URL)
        self.assertTrue((self.root/CONFIG['source_metadata']).exists())
        table=pd.read_csv(self.manifest)
        self.assertEqual(list(table.columns),['patient_id','arterial_path','segmentation_path'])
        self.assertEqual(table.patient_id.tolist(),self.patients)
        self.assertEqual(table.arterial_path[0],f'data/kits19/case_{self.patients[0][5:]}/imaging.nii.gz')
        before=self.manifest.read_bytes();self.run_setup()
        self.assertEqual(before,self.manifest.read_bytes());self.assertEqual(self.backups(),[]);self.assertEqual(self.fetch.call_count,1)
    def test_dicom_series_and_nifti_preference(self):
        self.csv()
        for p in self.patients:self.dicom(p)
        self.nifti(self.patients[0])
        self.assertEqual(self.run_setup(),SELECTED)
        table=pd.read_csv(self.manifest)
        self.assertTrue(table.arterial_path[0].endswith('imaging.nii.gz'))
        self.assertTrue(table.arterial_path[1].endswith(f'{self.patients[1]}/study/1'))
        self.assertTrue(table.segmentation_path[1].endswith(f'{self.patients[1]}/study/3'))
    def test_ambiguous_dicom_is_missing(self):
        self.csv()
        for p in self.patients[1:]:self.nifti(p)
        self.dicom(self.patients[0]);write_dicom(self.root/'data/manifest-1/C4KC-KiTS'/self.patients[0]/'study/4','arterial 2')
        self.assertEqual(self.run_setup(),SELECTED-1)
        self.assertIn('2 arterial and 1 segmentation series',self.output.getvalue())
    def test_missing_scan_limit(self):
        self.csv()
        for p in self.patients[6:]:self.nifti(p)
        with self.assertRaisesRegex(SetupStop,f'(?s)6 patients.*{self.patients[0]}: no case_XXXXX'):self.run_setup()
        self.assertIn(f'Scans found: {SELECTED-6} of {SELECTED}',self.output.getvalue());self.assertFalse(self.manifest.exists())
        self.nifti(self.patients[0]);self.assertEqual(self.run_setup(),SELECTED-5)
        before=self.manifest.read_bytes();self.run_setup() # Same scans: nothing to replace.
        self.assertEqual(before,self.manifest.read_bytes());self.assertEqual(self.backups(),[])
        self.nifti(self.patients[1]);self.assertEqual(self.run_setup(),SELECTED-4);self.assertEqual(len(self.backups()),1)
    def test_search_depth(self):
        self.csv()
        for p in self.patients[2:]:self.nifti(p)
        self.nifti(self.patients[0],'data/a/b/c/d');self.nifti(self.patients[1],'data/a/b/c/d/e')
        self.assertEqual(self.run_setup(),SELECTED-1);self.assertNotIn(self.patients[1],set(pd.read_csv(self.manifest).patient_id))
    def test_stale_manifest_is_backed_up(self):
        self.csv();self.manifest.parent.mkdir()
        stale='patient_id,arterial_path,segmentation_path\n'+''.join(f'{p},/gone/a,/gone/b\n' for p in self.patients)
        self.manifest.write_text(stale)
        with self.assertRaises(SetupStop):self.run_setup()
        self.assertEqual(self.manifest.read_text(),stale)
        for p in self.patients:self.nifti(p)
        self.run_setup();self.assertEqual([b.read_text() for b in self.backups()],[stale])
        self.assertEqual(len(pd.read_csv(self.manifest)),SELECTED)
    def test_no_csv(self):
        with self.assertRaisesRegex(SetupStop,'No clinical CSV'):self.run_setup()
        (self.root/'other.csv').write_text('a,b\n1,2\n')
        with self.assertRaisesRegex(SetupStop,'No clinical CSV'):self.run_setup()
        self.assertFalse(self.clinical.exists())
    def test_csv_choice(self):
        other=self.frame.assign(age_at_nephrectomy=1)
        self.csv('a.csv',other);self.csv('../b_Updated.csv') # The name containing "updated" wins, in the parent folder too.
        self.assertEqual(setup_inputs.find_clinical_csv(self.root).name,'b_Updated.csv')
        self.csv('data/c_updated.csv') # An identical copy is not a conflict.
        setup_inputs.find_clinical_csv(self.root)
        self.csv('data/d_updated.csv',other)
        with self.assertRaisesRegex(SetupStop,'(?s)Several different.*c_updated.*d_updated.*b_Updated'):self.run_setup()
        self.assertFalse(self.clinical.exists())
    def test_wrong_cohort_is_not_copied(self):
        self.csv()
        with self.assertRaisesRegex(SetupStop,'selects 60 patients, expected 183'):self.run_setup(183)
        self.assertFalse(self.clinical.exists())
    def test_bad_download_leaves_no_file(self):
        self.csv();self.fetch.side_effect=lambda url,path:(path.parent.mkdir(parents=True),path.write_text('<html>'))
        with self.assertRaisesRegex(SetupStop,'Could not download'):self.run_setup()
        self.assertFalse((self.root/CONFIG['source_metadata']).exists())

class GpuFixTests(unittest.TestCase):
    def test_determinism_warns_only(self):
        seed_all(1);self.assertTrue(torch.are_deterministic_algorithms_enabled());self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())
    def test_cuda_rng_restored_only_when_saved(self):
        with mock.patch.object(torch.cuda,'set_rng_state_all') as restore:
            restore_cuda_rng({'cuda_rng':None});restore_cuda_rng({});restore.assert_not_called()
            gpu=mock.Mock();restore_cuda_rng({'cuda_rng':[gpu]})
            restore.assert_called_once_with([gpu.cpu.return_value])

if __name__=='__main__':unittest.main()
