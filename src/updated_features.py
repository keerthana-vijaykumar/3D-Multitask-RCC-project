"""Frozen renal UNEST features for matched deterministic CT/mask augmentation views."""
import hashlib,json,logging,time
from pathlib import Path
import numpy as np
import torch
from .frozen_features import load_encoder
from .updated_data import training_volume
from .updated_models import region_embeddings
from .utils import write_json,fingerprint
LOG=logging.getLogger('renal_updated')

def extract_updated_features(records,config: dict) -> tuple[np.ndarray,str]:
    out=Path(config['output_dir']);directory=out/'frozen_feature_cache';directory.mkdir(exist_ok=True)
    encoder=load_encoder(config['bundle'],out)
    checkpoint=json.loads((out/'checkpoint_load_audit.json').read_text())['checkpoint_sha256']
    schema={'checkpoint_sha256':checkpoint,'preprocessing':config['preprocessing'],'views':config['train_views'],
            'seed':config['seed'],'pooling_source':fingerprint('src/updated_models.py'),'augment_source':fingerprint('src/updated_data.py')}
    key=hashlib.sha256(json.dumps(schema,sort_keys=True).encode()).hexdigest()
    vectors=[]
    for i,row in enumerate(records.itertuples(index=False)):
        started=time.monotonic();source_hash=fingerprint(row.volume_path)
        path=directory/f'{row.patient_id}_{key}_{source_hash[:16]}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as data:bank=data['features']
        else:
            volume=np.load(row.volume_path);views=[]
            for view in range(config['train_views']+1):
                image=training_volume(volume,row.patient_id,view,config['seed'])[None]
                with torch.inference_mode():
                    final,hidden=encoder(image[:,:1])
                    guided=region_embeddings(final,hidden[1],image,True)
                    unguided=region_embeddings(final,hidden[1],image,False)
                views.append(torch.stack([guided[0],unguided[0]]).numpy().copy())
            bank=np.stack(views)
            temporary=path.with_suffix('.tmp')
            with temporary.open('wb') as h:np.savez_compressed(h,features=bank)
            temporary.replace(path)
        if bank.shape!=(config['train_views']+1,2,1920) or not np.isfinite(bank).all():
            raise ValueError(f'Invalid frozen feature bank for {row.patient_id}')
        vectors.append(bank)
        LOG.info('UNEST FEATURES %s/%s %s seconds=%.2f',i+1,len(records),row.patient_id,time.monotonic()-started)
        write_json(out/'feature_progress.json',{'completed':len(vectors),'total':len(records),'last_patient':row.patient_id})
    matrix=np.stack(vectors)
    np.save(out/'frozen_features.npy',matrix)
    write_json(out/'feature_manifest.json',{'schema':schema,'patient_ids':records.patient_id.tolist(),
                'matrix_sha256':hashlib.sha256(matrix.tobytes()).hexdigest(),'shape':list(matrix.shape),
                'notes':'View 0 only for validation/test. Views 0..K selected deterministically per training patient/epoch for both models.'})
    return matrix,hashlib.sha256(matrix.tobytes()).hexdigest()
