"""Strict pretrained UNEST loading and label-free segmentation-guided feature caching."""
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .dicom_loader import load_pair
from .preprocessing import preprocess
from .utils import write_json, fingerprint

LOG=logging.getLogger('renal_probe')

def file_digest(path: Path) -> str:
    """Stream large artifacts rather than loading them into memory for hashing."""
    h=hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def load_encoder(bundle: str, output: Path) -> nn.Module:
    """Load every published model tensor strictly before retaining the frozen encoder."""
    from .vendor.renal_unest.unest import UNesT
    root=Path(bundle); provenance=json.loads((root/'provenance.json').read_text())
    expected=provenance['file_sha256']['models/model.pt']
    actual=file_digest(root/'models/model.pt')
    if actual!=expected or actual!='8928e88771d31945c51d1b302a8448825e6f9861a543a6e1023acb9576840962':
        raise ValueError('Pretrained checkpoint hash mismatch')
    model=UNesT(in_channels=1,out_channels=4)
    state=torch.load(root/'models/model.pt',map_location='cpu',weights_only=True)
    # MONAI CheckpointSaver may wrap the state dictionary under its load_dict key.
    checkpoint_container='model' if 'model' in state and isinstance(state['model'],dict) else 'state_dict'
    if checkpoint_container=='model':
        state=state['model']
    result=model.load_state_dict(state,strict=True)
    encoder=model.nestViT
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    encoder.eval()
    source=json.loads(Path('src/vendor/renal_unest/SOURCE.json').read_text())
    for relative,record in source['files'].items():
        if fingerprint(Path('src/vendor/renal_unest')/relative)!=record['local_sha256']:
            raise ValueError(f'Vendored architecture changed: {relative}')
    write_json(output/'checkpoint_load_audit.json',{
        'checkpoint_sha256':actual,'repository':provenance['repository'],'revision':provenance['revision'],
        'strict_full_model_load':True,'checkpoint_container':checkpoint_container,
        'missing_keys':result.missing_keys,'unexpected_keys':result.unexpected_keys,
        'full_model_parameter_count':sum(p.numel() for p in model.parameters()),
        'encoder_parameter_count':sum(p.numel() for p in encoder.parameters()),
        'encoder_trainable_parameters':sum(p.numel() for p in encoder.parameters() if p.requires_grad),
        'vendor_source':source,'pretraining_overlap':'Published ImageVU renal cohort; patient-level overlap not independently verifiable.'})
    return encoder

def regional_pool(features: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    """Pool tumor, kidney and body context using fractional voxel occupancy.

    Adaptive average pooling computes region occupancy, not segmentation label
    interpolation. It preserves a tiny tumor's contribution on coarse feature grids.
    """
    labels=image[:,1:2]
    tumor=(labels>.75).to(features.dtype)
    kidney=(labels>0).to(features.dtype)
    context=((image[:,:1]>0) & (labels==0)).to(features.dtype)
    outputs=[]
    for name,mask in [('tumor',tumor),('kidney',kidney),('context',context)]:
        occupancy=F.adaptive_avg_pool3d(mask,features.shape[2:])
        denominator=occupancy.sum(dim=(2,3,4))
        if (denominator<=0).any():
            raise ValueError(f'Empty {name} region at feature pooling')
        outputs.append((features*occupancy).sum(dim=(2,3,4))/denominator)
    return torch.cat(outputs,dim=1)

@torch.inference_mode()
def encode(encoder: nn.Module, image: torch.Tensor) -> torch.Tensor:
    """Combine fine 24-cubed and final 6-cubed feature levels, without decoder execution."""
    encoder.eval()
    final,hidden=encoder(image[:,:1])
    return torch.cat([regional_pool(hidden[1],image),regional_pool(final,image)],dim=1)

def processed_montage(image: np.ndarray, path: Path) -> None:
    """Record alignment in the actual preprocessed model grid."""
    import matplotlib.pyplot as plt
    points=np.argwhere(image[1]>.75)
    center=np.median(points,axis=0).astype(int)
    fig,axes=plt.subplots(2,3,figsize=(10,7))
    for column,axis in enumerate([2,1,0]):
        scan=np.take(image[0],center[axis],axis=axis).T
        mask=np.take(image[1],center[axis],axis=axis).T
        for row in range(2):
            axes[row,column].imshow(scan,cmap='gray',vmin=0,vmax=1,origin='lower')
            if row:
                axes[row,column].imshow(np.ma.masked_equal(mask,0),alpha=.4,cmap='autumn',vmin=.5,vmax=1,origin='lower')
            axes[row,column].set_axis_off()
    fig.tight_layout(); path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path); plt.close(fig)

def extract_features(records, config: dict, run: Path, limit=None) -> tuple[np.ndarray,list[str],str]:
    """Extract fixed, label-free representations; never silently drop a failed patient."""
    audit=json.loads((run/'checkpoint_load_audit.json').read_text()) if (run/'checkpoint_load_audit.json').exists() else None
    encoder=load_encoder(config['bundle'],run)
    audit=json.loads((run/'checkpoint_load_audit.json').read_text())
    cache=Path(config['feature_cache']); cache.mkdir(parents=True,exist_ok=True)
    selected=records.iloc[:limit] if limit else records
    values=[]; identifiers=[]; details=[]
    signature={'checkpoint':audit['checkpoint_sha256'],'vendor':audit['vendor_source'],
               'preprocessing':config['preprocessing'],'extractor_sha256':fingerprint(__file__),
               'regions':['tumor','kidney_including_tumor','body_context_outside_mask'],
               'levels':['first_transformer_level','final_normalized_level']}
    for index,row in enumerate(selected.itertuples(index=False)):
        started=time.monotonic()
        sources=[{'path':str(Path(p).resolve()),'size':Path(p).stat().st_size,'mtime_ns':Path(p).stat().st_mtime_ns}
                 for p in [row.arterial_path,row.segmentation_path]]
        key=hashlib.sha256(json.dumps([signature,sources],sort_keys=True).encode()).hexdigest()
        path=cache/f'{row.patient_id}_{key}.npz'
        try:
            if path.exists():
                with np.load(path,allow_pickle=False) as data:
                    vector=data['features']; metadata=json.loads(str(data['metadata']))
            else:
                ct,mask=load_pair(row.arterial_path,row.segmentation_path)
                image,metadata=preprocess(ct,mask,config['preprocessing'],return_metadata=True)
                tensor=torch.from_numpy(image)[None]
                vector=encode(encoder,tensor)[0].cpu().numpy().copy()
                metadata.update(patient_id=row.patient_id,sources=sources,signature=signature)
                temporary=path.with_suffix('.tmp')
                with temporary.open('wb') as handle:
                    np.savez_compressed(handle,features=vector,metadata=json.dumps(metadata,default=str))
                temporary.replace(path)
                if index<3:
                    processed_montage(image,run/'qc_visualizations'/f'{row.patient_id}.png')
            if vector.shape!=(1920,) or not np.isfinite(vector).all():
                raise ValueError(f'Invalid embedding shape/values: {vector.shape}')
            values.append(vector); identifiers.append(row.patient_id)
            details.append({'patient_id':row.patient_id,'cache_path':str(path),'cache_sha256':file_digest(path),
                            'feature_count':len(vector),'processing_seconds':time.monotonic()-started,
                            'effective_spacing_mm':metadata['effective_spacing_mm']})
            LOG.info('FEATURE %s/%s %s shape=%s seconds=%.2f',index+1,len(selected),row.patient_id,vector.shape,time.monotonic()-started)
            write_json(run/'feature_progress.json',{'completed':len(values),'total':len(selected),'last_patient':row.patient_id})
        except Exception as exc:
            # Fail the entire experiment with an explicit patient artifact; never continue silently.
            write_json(run/'feature_failure.json',{'patient_id':row.patient_id,'arterial_path':row.arterial_path,
                'segmentation_path':row.segmentation_path,'error_type':type(exc).__name__,'message':str(exc)})
            LOG.exception('Feature extraction failed for %s',row.patient_id)
            raise
    matrix=np.stack(values)
    feature_hash=hashlib.sha256(matrix.tobytes()).hexdigest()
    write_json(run/'feature_manifest.json',{'patients':details,'signature':signature,'matrix_sha256':feature_hash})
    np.save(run/'frozen_features.npy',matrix)
    write_json(run/'feature_patient_ids.json',identifiers)
    return matrix,identifiers,feature_hash
