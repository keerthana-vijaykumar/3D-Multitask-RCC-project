"""Audited three-subtype cohort, masked four-task labels and paired preprocessing."""
import hashlib
import json
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_propagation
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler

from .augmentation import augment
from .dicom_loader import load_pair
from .patient_matching import canonical_id
from .preprocessing import preprocess
from .qc import check_pair
from .utils import write_json,fingerprint

TASKS=['subtype','grade','necrosis','stage']
CLASSES={'subtype':['clear_cell_rcc','papillary','chromophobe'],
         'grade':['low_1_2','high_3_4'],'necrosis':['absent','present'],
         'stage':['pT1_pT2','pT3_pT4']}
BASE_NUMERIC=['age_at_nephrectomy','body_mass_index','radiographic_size']
BASE_CATEGORICAL=['gender']
LOG=logging.getLogger('renal_updated')

def clinical_transformer(variant: str) -> ColumnTransformer:
    numeric=BASE_NUMERIC.copy();categorical=BASE_CATEGORICAL.copy()
    if variant!='no_smoking':
        categorical.append('smoking_history')
    if variant=='postoperative_ischemia':
        numeric.append('ischemia_minutes');categorical.append('ischemia_status')
    return ColumnTransformer([
        ('numeric',Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())]),numeric),
        ('categorical',Pipeline([('impute',SimpleImputer(strategy='constant',fill_value='missing')),
          ('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),categorical)])

def clinical_labels(config: dict) -> pd.DataFrame:
    data=pd.read_csv(config['clinical_path'],dtype={'patient_id':str,'pathology_t_stage':str,'ischemia_time':str})
    data['patient_id']=data.patient_id.map(canonical_id)
    if data.patient_id.isna().any() or data.patient_id.duplicated().any():
        raise ValueError('Clinical IDs must be nonmissing and unique after canonicalization')
    data['tumor_histologic_subtype']=data.tumor_histologic_subtype.str.strip().str.lower()
    data['smoking_history']=data.smoking_history.str.strip().str.lower()
    allowed={'never_smoked','previous_smoker','current_smoker'}
    unexpected=set(data.smoking_history.dropna())-allowed
    if unexpected:
        raise ValueError(f'Unexpected smoking categories: {unexpected}')
    data['ischemia_minutes']=pd.to_numeric(data.ischemia_time,errors='coerce')
    data['ischemia_status']=np.where(data.ischemia_minutes.notna(),'measured',np.where(data.ischemia_time.eq('not_applicable'),'not_applicable','missing'))
    if (data.ischemia_minutes.dropna()<0).any():
        raise ValueError('Negative ischemia time')
    data['subtype']=data.tumor_histologic_subtype.map({v:i for i,v in enumerate(CLASSES['subtype'])}).fillna(-1).astype(int)
    grade=pd.to_numeric(data.tumor_isup_grade,errors='coerce')
    if not set(grade.dropna()).issubset({1,2,3,4}):
        raise ValueError('Unexpected grade value; do not coerce to binary')
    grade_applicable=data.tumor_histologic_subtype.isin(['clear_cell_rcc','papillary']) & grade.notna()
    data['grade']=np.where(grade_applicable,(grade>=3).astype(int),-1)
    def necrosis(value):
        if pd.isna(value):return -1
        text=str(value).strip().lower()
        if text in ['true','1']:return 1
        if text in ['false','0']:return 0
        if text in ['not_applicable','na','n/a']:return -1
        raise ValueError(f'Unexpected necrosis value: {value}')
    data['necrosis']=data.tumor_necrosis.map(necrosis)
    # Explicitly keep benign disease distinct from a malignant T category.
    stage=data.pathology_t_stage.str.strip().str.lower().str.replace('pt','',regex=False)
    benign=stage.eq('0')
    data.loc[benign,'necrosis']=-1
    data['stage']=np.where(stage.isin(['1','1a','1b','2','2a','2b']),0,
                   np.where(stage.isin(['3','3a','3b','3c','4']),1,-1))
    invalid=~stage.isin(['0','1','1a','1b','2','2a','2b','3','3a','3b','3c','4']) & stage.notna()
    if invalid.any():
        raise ValueError(f'Unrecognized T-stage values: {stage[invalid].unique()}')
    if data.loc[benign,'malignant'].astype(str).str.lower().ne('false').any():
        raise ValueError('Stage-0 code conflicts with malignancy flag; requires review')
    data['grade_applicability']=np.where(data.tumor_histologic_subtype.eq('chromophobe'),'not_applicable',
                                        np.where(grade.notna(),'observed','missing'))
    data['necrosis_applicability']=np.where(benign,'not_applicable_benign',np.where(data.necrosis>=0,'observed','missing_unknown'))
    return data

def label_counts(data: pd.DataFrame) -> dict:
    return {t:{'valid':int((data[t]>=0).sum()),'masked':int((data[t]<0).sum()),
               'classes':{name:int((data[t]==i).sum()) for i,name in enumerate(CLASSES[t])}} for t in TASKS}

def audit_columns(config: dict,out: Path) -> None:
    raw=pd.read_csv(config['clinical_path']);rows=[]
    for column in raw:
        if column in ['tumor_histologic_subtype','tumor_isup_grade','tumor_necrosis','pathology_t_stage']:
            category,reason='TARGET','Four-task target only; missing/inapplicable labels are masked'
        elif column=='patient_id':
            category,reason='EXCLUDED_IDENTIFIER','Matching and patient-level partitions only'
        elif column in BASE_NUMERIC+BASE_CATEGORICAL+['smoking_history']:
            category,reason='INCLUDED_PREOPERATIVE_FEATURE','Available preoperatively; age at nephrectomy approximates age at prediction'
        elif column in ['pathologic_size','ischemia_time']:
            category,reason='EXCLUDED_POSTOPERATIVE_FEATURE',('Intraoperative measurement; exploratory postoperative arm only' if column=='ischemia_time' else 'Resected-specimen pathology; not available preoperatively')
        elif column=='malignant':
            category,reason='EXCLUDED_DATA_LEAKAGE','Pathology-derived outcome proxy; cohort coding audit only'
        else:
            category,reason='EXCLUDED_OTHER','Preoperative availability not established'
        rows.append(dict(column=column,classification=category,reason=reason,missing=int(raw[column].isna().sum())))
    pd.DataFrame(rows).to_csv(out/'clinical_feature_audit.csv',index=False)

def balanced_folds(data: pd.DataFrame,k: int,seed: int) -> np.ndarray:
    """Deterministic iterative marginal stratification over all observed/missing task labels."""
    encodings=[]
    for t in TASKS:
        for value in sorted(data[t].unique()):
            encodings.append(data[t].eq(value).to_numpy(int))
    y=np.stack(encodings,axis=1);rng=np.random.default_rng(seed)
    remaining=np.ones(len(data),bool);assignment=np.full(len(data),-1,int)
    capacity=np.full(k,len(data)//k);capacity[:len(data)%k]+=1
    desired=np.tile(y.sum(0)/k,(k,1)).astype(float)
    while remaining.any():
        frequencies=y[remaining].sum(0);positive=frequencies[frequencies>0]
        label=int(np.flatnonzero(frequencies==positive.min())[0])
        indexes=np.flatnonzero(remaining&(y[:,label]==1));rng.shuffle(indexes)
        for index in indexes:
            candidates=np.flatnonzero(capacity>0)
            best=candidates[np.isclose(desired[candidates,label],desired[candidates,label].max())]
            best=best[capacity[best]==capacity[best].max()]
            fold=int(rng.choice(best));assignment[index]=fold;capacity[fold]-=1
            desired[fold]-=y[index];remaining[index]=False
    return assignment

def background_qc_view(ct,mask) -> tuple[nib.Nifti1Image,dict]:
    """Certify sparse border-connected HU sentinels outside segmentation for QC only."""
    image=np.asarray(ct.dataobj,dtype=np.float32);seg=np.asarray(mask.dataobj)
    bad=image < -4096
    if not bad.any():return ct,{'applied':False}
    values=np.unique(image[bad]);connected=0
    if len(values)!=1 or bad.mean()>.005 or (bad&(seg>0)).any():
        raise ValueError('IMPLAUSIBLE_HU: outliers are not sparse constant background outside masks')
    for z in range(image.shape[2]):
        plane=bad[:,:,z];seed=np.zeros_like(plane)
        seed[0]=plane[0];seed[-1]=plane[-1];seed[:,0]=plane[:,0];seed[:,-1]=plane[:,-1]
        connected+=int(binary_propagation(seed,mask=plane).sum())
    if connected!=int(bad.sum()):
        raise ValueError('IMPLAUSIBLE_HU: outlier pixels not connected to in-plane image borders')
    copy=image.copy();copy[bad]=-1024
    return nib.Nifti1Image(copy,ct.affine),{'applied':True,'source_value':float(values[0]),'voxels':int(bad.sum()),
        'fraction':float(bad.mean()),'masked_voxels_affected':0,'all_border_connected':True,
        'policy':'QC-only background-sentinel view; original CT unchanged; HU clipping yields identical model input'}

def training_volume(volume: np.ndarray,pid: str,view: int,seed: int) -> torch.Tensor:
    """The same finite, deterministic augmentation bank is used by both backbones."""
    tensor=torch.from_numpy(np.asarray(volume,dtype=np.float32).copy())
    if view==0:return tensor
    local_seed=int(hashlib.sha256(f'{seed}:{pid}:{view}'.encode()).hexdigest()[:15],16)
    generator=torch.Generator().manual_seed(local_seed)
    candidate=augment(tensor,generator)
    tumor=candidate[1]>.5
    if not tumor.any() or any(tumor.select(axis,0).any() or tumor.select(axis,tumor.shape[axis]-1).any() for axis in range(3)):
        # Reject a transform that loses/clips the tumor, rather than changing cohort eligibility.
        return tensor
    return candidate

def prepare_updated(config: dict,refresh=False) -> pd.DataFrame:
    """Validate every selected scan, materialize common inputs, and freeze new patient folds."""
    out=Path(config['output_dir']);out.mkdir(parents=True,exist_ok=True)
    existing=out/'dataset_manifest.csv'
    cached_records={};cached_qc={}
    if existing.exists():
        provenance=json.loads((out/'cohort_provenance.json').read_text())
        if provenance['clinical_sha256']!=fingerprint(config['clinical_path']) or provenance['preprocessing']!=config['preprocessing']:
            raise ValueError('Updated cohort exists with different data/preprocessing; use a new output directory')
        if not refresh:return pd.read_csv(existing)
        cached_records=pd.read_csv(existing).set_index('patient_id').to_dict('index')
        cached_qc={r['patient_id']:r for r in json.loads((out/'imaging_qc_details.json').read_text())}
    data=clinical_labels(config);audit_columns(config,out)
    source=Path(config['source_metadata'])
    if not source.exists():raise FileNotFoundError('Original KiTS JSON required for coding verification')
    original={canonical_id(x['case_id']):x for x in json.loads(source.read_text())}
    source_findings=[]
    for row in data.itertuples(index=False):
        orig=original.get(row.patient_id)
        if orig is None:raise ValueError(f'Patient absent from original KiTS metadata: {row.patient_id}')
        for field in ['tumor_histologic_subtype','pathology_t_stage','tumor_necrosis','tumor_isup_grade','smoking_history']:
            a=getattr(row,field);b=orig.get(field)
            if (pd.isna(a) and b is None) or str(a).lower()==str(b).lower():continue
            if field=='tumor_isup_grade' and pd.notna(a) and b is not None and float(a)==float(b):continue
            source_findings.append({'patient_id':row.patient_id,'column':field,'updated':str(a),'original':str(b)})
    old=pd.read_csv(config['previous_manifest']).set_index('patient_id')
    volume_dir=out/'volumes';volume_dir.mkdir(exist_ok=True)
    selected=data.loc[data.subtype>=0].sort_values('patient_id').copy()
    included=[];skips=[];imaging=[]
    raw_audit=data[['patient_id','tumor_histologic_subtype','pathology_t_stage','tumor_isup_grade','tumor_necrosis','grade_applicability','necrosis_applicability']].copy()
    raw_audit.to_csv(out/'label_applicability_audit.csv',index=False)
    for row in data.loc[data.subtype<0].itertuples(index=False):
        skips.append({'patient_id':row.patient_id,'reason':'EXCLUDED_HISTOLOGIC_SUBTYPE','detail':row.tumor_histologic_subtype})
    for position,row in enumerate(selected.itertuples(index=False)):
        try:
            if row.patient_id in cached_records:
                cached=cached_records[row.patient_id]
                path=Path(cached['volume_path']);meta=json.loads(path.with_suffix('.json').read_text())
                paths=[Path(cached['arterial_path']),Path(cached['segmentation_path'])]
                stats=[{'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in paths]
                if stats!=meta['source_stats']:raise ValueError('Source imaging changed; prepare a new output directory')
                volume=np.load(path,mmap_mode='r')
                if volume.shape!=(2,*config['preprocessing']['roi_shape']) or not np.isfinite(volume).all():raise ValueError('Invalid existing volume')
                record=row._asdict();record.update({k:cached[k] for k in ['volume_path','arterial_path','segmentation_path','qc_pass']})
                included.append(record);imaging.append(cached_qc[row.patient_id])
                continue
            if row.patient_id not in old.index:raise ValueError('NO_ID_MATCH: patient absent from prior imaging inventory')
            prior=old.loc[row.patient_id]
            ctpath,maskpath=Path(prior.arterial_path),Path(prior.segmentation_path)
            if ctpath.is_dir():
                # Failed old cases retain raw paths; use their identity-matched cached pair when available.
                cached=Path(config['nifti_root'])/('case_'+row.patient_id.split('-')[1])
                if (cached/'imaging.nii.gz').exists():
                    provenance=json.loads((cached/'conversion.json').read_text())
                    if str(provenance.get('series_description','')).lower()!='arterial':raise ValueError('MISSING_ARTERIAL: invalid conversion provenance')
                    from .series_finder import discover
                    from .qc import cached_pair
                    series=discover(Path(config['dicom_root'])/row.patient_id)
                    a=[s for s in series if s['phase']=='arterial'];s=[s for s in series if s['phase']=='segmentation']
                    if len(a)!=1 or len(s)!=1:raise ValueError('AMBIGUOUS_ARTERIAL_SERIES')
                    ct,mask,cp,mp=cached_pair(row.patient_id,a[0],s[0],config)
                    ctpath,maskpath=Path(cp),Path(mp)
                else:
                    ct,mask=load_pair(str(ctpath),str(maskpath))
            else:
                ct,mask=load_pair(str(ctpath),str(maskpath))
            array=np.asarray(ct.dataobj,dtype=np.float32);labels=np.asarray(mask.dataobj,dtype=np.uint8)
            ct=nib.Nifti1Image(array,ct.affine);mask=nib.Nifti1Image(labels,mask.affine)
            background={'applied':False}
            try:
                stats=check_pair(ct,mask,config)
                qc_view=ct
            except ValueError as error:
                if not str(error).startswith('IMPLAUSIBLE_HU:'):
                    raise
                qc_view,background=background_qc_view(ct,mask)
                stats=check_pair(qc_view,mask,config)
            if background['applied']:
                low,high=config['preprocessing']['hu_clip']
                if not np.array_equal(np.clip(array,low,high),np.clip(np.asarray(qc_view.dataobj),low,high)):
                    raise ValueError('Background handling changes model input; cannot accept automatically')
            points=np.where(labels==config['preprocessing']['tumor_label'])
            if any(p.min()==0 or p.max()==labels.shape[i]-1 for i,p in enumerate(points)):
                raise ValueError('TUMOR_TOUCHES_SOURCE_BORDER: review scan coverage')
            volume,metadata=preprocess(ct,mask,config['preprocessing'],return_metadata=True)
            volume[1]=(volume[1]>.75).astype(np.float32) # Two channels: CT and binary tumor mask.
            tumor=volume[1]>0
            if not tumor.any():raise ValueError('TUMOR_LOST_AFTER_PREPROCESSING')
            if any(np.take(tumor,[0,tumor.shape[i]-1],axis=i).any() for i in range(3)):
                raise ValueError('TUMOR_TRUNCATED_IN_MODEL_GRID')
            path=volume_dir/f'{row.patient_id}.npy';np.save(path,volume)
            write_json(path.with_suffix('.json'),dict(patient_id=row.patient_id,arterial_path=str(ctpath),segmentation_path=str(maskpath),
                source_stats=[{'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in [ctpath,maskpath]],
                background_qc=background,final_tumor_voxels=int(tumor.sum()),truncated=False,**metadata))
            record=row._asdict();record.update(volume_path=str(path),arterial_path=str(ctpath),segmentation_path=str(maskpath),qc_pass=True)
            included.append(record);imaging.append(dict(patient_id=row.patient_id,background_qc=background,**stats))
            if position<3 or background['applied']:
                from .frozen_features import processed_montage
                processed_montage(volume,out/'qc_visualizations'/f'{row.patient_id}.png')
            LOG.info('PREPARE %s/%s %s labels=%s',position+1,len(selected),row.patient_id,{t:getattr(row,t) for t in TASKS})
        except Exception as exc:
            LOG.exception('Updated image/QC failure for %s',row.patient_id)
            skips.append({'patient_id':row.patient_id,'reason':'IMAGE_QC_FAILED','detail':f'{type(exc).__name__}: {exc}'})
        pd.DataFrame(included).to_csv(out/'dataset_manifest.partial.csv',index=False)
        pd.DataFrame(skips).to_csv(out/'skipped_cases.csv',index=False)
    records=pd.DataFrame(included).sort_values('patient_id').reset_index(drop=True)
    if len(records)<15:raise ValueError('Too few QC-passed selected patients')
    records['fold']=balanced_folds(records,config['training']['folds'],config['seed'])
    records.to_csv(existing,index=False);records.to_csv(out/'splits.csv',index=False)
    write_json(out/'imaging_qc_details.json',imaging)
    grade_na=data.loc[data.tumor_histologic_subtype.eq('chromophobe'),'grade'].eq(-1).all()
    summary={'starting_patients':len(data),'subtype_selected_patients':len(selected),'modeling_patients':len(records),
      'excluded_patients':len(data)-len(records),'selected_before_qc_counts':label_counts(selected),'final_label_counts':label_counts(records),
      'selected_original_T_stage':selected.pathology_t_stage.value_counts().to_dict(),
      'final_original_T_stage':records.pathology_t_stage.value_counts().to_dict(),
      'smoking_counts':records.smoking_history.fillna('missing').value_counts().to_dict(),
      'ischemia_status':records.ischemia_status.value_counts().to_dict(),
      'missingness':{c:int(data[c].isna().sum()) for c in pd.read_csv(config['clinical_path']).columns},
      'coding_checks':{'stage_zero_n':int(data.pathology_t_stage.eq('0').sum()),'stage_zero_benign_verified':True,
                      'chromophobe_grades_masked':bool(grade_na),'missing_necrosis_in_selected_malignant_cases':selected.loc[selected.necrosis<0,'patient_id'].tolist(),
                      'clinician_discrepancy':'Five selected malignant cases have source-confirmed missing necrosis; these are unknown/masked, not automatically benign or negative.'},
      'source_metadata_differences':source_findings,'exclusions':pd.DataFrame(skips).reason.value_counts().to_dict(),
      'background_sentinel_recoveries':[x['patient_id'] for x in imaging if x['background_qc']['applied']],
      'sources':{'grading':'https://uroweb.org/guidelines/renal-cell-carcinoma/chapter/epidemiology-aetiology-and-pathology',
                 'original_kits':'https://github.com/neheller/kits19/blob/master/data/kits.json'},
      'stage_grouping':'pT1/pT2 versus pT3/pT4; benign code 0 never treated as malignant stage',
      'feature_policy':'Smoking preoperative; ischemia intraoperative and restricted to postoperative exploratory arm'}
    write_json(out/'dataset_summary.json',summary)
    write_json(out/'split_audit.json',{'method':'greedy iterative observed/missing four-task marginal stratification','seed':config['seed'],
       'partition_rule':'outer fold f test; (f+1) modulo K validation; remaining train',
       'fold_counts':records.fold.value_counts().sort_index().to_dict(),
       'label_counts_by_fold':{str(f):label_counts(records.loc[records.fold==f]) for f in range(config['training']['folds'])}})
    write_json(out/'cohort_provenance.json',{'clinical_sha256':fingerprint(config['clinical_path']),
       'source_json_sha256':fingerprint(config['source_metadata']),'preprocessing':config['preprocessing'],
       'config':config,'input_qc_count':len(records),'old_experiments_modified':False})
    (out/'dataset_report.md').write_text('# Updated cohort and labels\n\n'+json.dumps(summary,indent=2,default=str)+'\n')
    return records
