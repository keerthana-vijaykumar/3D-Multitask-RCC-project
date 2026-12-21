"""Four-task inference and 3D Grad-CAM in the model grid, with explicit applicability."""
import json,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from scipy.ndimage import binary_dilation
from .frozen_features import load_encoder
from .updated_data import TASKS,CLASSES
from .updated_models import FourTaskModel,region_embeddings
from .preprocessing import preprocess
from .dicom_loader import load_pair
from .qc import check_pair
from .utils import write_json

def restore_updated(checkpoint):
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if state.get('model_type')!='updated_four_task':raise ValueError('Expected a trusted updated four-task checkpoint')
    model=FourTaskModel(state['backbone'],state['clinical_dim'],state['tasks'],state['variant'],state['config']['training']['dropout'])
    model.load_state_dict(state['model'],strict=True);model.eval()
    return model,state

def raw_forward(model,state,image,clinical,encoder=None):
    if state['backbone']=='unest_frozen':
        if encoder is None:raise ValueError('Frozen encoder required for new-image inference')
        final,hidden=encoder(image[:,:1])
        vector=region_embeddings(final,hidden[1],image,guided=state['variant']!='no_mask')
        scaler=state['feature_scaler'];mean=torch.as_tensor(scaler.mean_,dtype=vector.dtype);scale=torch.as_tensor(scaler.scale_,dtype=vector.dtype)
        return model((vector-mean)/scale,clinical),hidden[1]
    if state['backbone']=='clinical_only':return model(torch.zeros(1),clinical),None
    values=image.clone()
    if state['variant']=='no_mask':values[:,1]=0
    return model(values,clinical),model.encoder.cam_features

def explain_checkpoint(checkpoint: str,row,config: dict,output: Path):
    """Generate task-specific maps from an actual outer-test example, without optimization."""
    model,state=restore_updated(checkpoint);output.mkdir(parents=True,exist_ok=True)
    clinical=torch.tensor(state['clinical_transformer'].transform(pd.DataFrame([row])),dtype=torch.float32)
    image=torch.from_numpy(np.load(row.volume_path))[None].requires_grad_(True)
    ct,mask=load_pair(row.arterial_path,row.segmentation_path)
    anatomical=preprocess(ct,mask,config['preprocessing'])
    tumor=anatomical[1]>.75;kidney=(anatomical[1]>0)&~tumor
    ring=binary_dilation(tumor,iterations=2)&~tumor
    if not np.array_equal(tumor,image.detach().numpy()[0,1]>.5):raise ValueError('Explainability geometry/preprocessing mismatch')
    if state['backbone']=='clinical_only':raise ValueError('No spatial explanation for clinical-only model')
    with tempfile.TemporaryDirectory() as temporary:
        encoder=load_encoder(config['bundle'],Path(temporary)) if state['backbone']=='unest_frozen' else None
        summaries={}
        for task in state['tasks']:
            if task=='grade' and int(row.grade)<0:
                summaries[task]={'skipped':'WHO/ISUP grade inapplicable or unobserved for this example'};continue
            model.zero_grad(set_to_none=True)
            outputs,activation=raw_forward(model,state,image,clinical,encoder)
            chosen=int(outputs[task].argmax(1))
            gradient=torch.autograd.grad(outputs[task][0,chosen],activation)[0]
            weights=gradient.mean(dim=(2,3,4),keepdim=True)
            heat=F.relu((weights*activation).sum(1,keepdim=True))
            heat=F.interpolate(heat,size=image.shape[2:],mode='trilinear',align_corners=False)[0,0].detach().numpy()
            maximum=float(heat.max())
            if maximum>0:heat=heat/maximum
            total=float(heat.sum())
            summaries[task]={'predicted_class':CLASSES[task][chosen],'map_all_zero':maximum==0,
                'tumor_attention_fraction':float(heat[tumor].sum()/total) if total else None,
                'tumor_volume_fraction':float(tumor.mean()),
                'boundary_ring_attention_fraction':float(heat[ring].sum()/total) if total else None,
                'kidney_outside_tumor_attention_fraction':float(heat[kidney].sum()/total) if total else None,
                'notes':'Relative positive Grad-CAM mass; model-grid coordinates, not causal or diagnostic evidence. Boundary ring is two model voxels.'}
            np.savez_compressed(output/f'{task}_gradcam.npz',heatmap=heat,patient_id=row.patient_id,
                                 coordinates='preprocessed model input grid',predicted_class=CLASSES[task][chosen])
            import matplotlib.pyplot as plt
            center=np.median(np.argwhere(tumor),axis=0).astype(int);fig,axes=plt.subplots(1,3,figsize=(12,4))
            for ax,axis in zip(axes,[2,1,0]):
                ax.imshow(np.take(image.detach().numpy()[0,0],center[axis],axis=axis).T,cmap='gray',vmin=0,vmax=1,origin='lower')
                ax.imshow(np.take(heat,center[axis],axis=axis).T,cmap='hot',alpha=.4,vmin=0,vmax=1,origin='lower')
                ax.contour(np.take(tumor,center[axis],axis=axis).T,levels=[.5],colors=['cyan']);ax.set_axis_off()
            fig.suptitle(f'{row.patient_id} {task}: {CLASSES[task][chosen]}');fig.tight_layout();fig.savefig(output/f'{task}_overlay.png');plt.close(fig)
        write_json(output/'attention_summary.json',{'patient_id':row.patient_id,'tasks':summaries,'physician_review':'pending','interpretation':'Maps alone do not demonstrate clinical or causal relevance; compare controlled ablations.'})

def infer_updated(checkpoint: str,arterial: str,segmentation: str,clinical_json: str,known_subtype=None):
    model,state=restore_updated(checkpoint);config=state['config']
    torch.set_num_threads(config.get('cpu_threads',2))
    ct,mask=load_pair(arterial,segmentation)
    source_tumor=np.asarray(mask.dataobj)==config['preprocessing']['tumor_label']
    if source_tumor.any() and any(np.take(source_tumor,[0,source_tumor.shape[i]-1],axis=i).any() for i in range(3)):
        raise ValueError('Tumor touches source border; review coverage before inference')
    # Same documented border-background policy as updated cohort QC.
    try:check_pair(ct,mask,config)
    except ValueError as error:
        if not str(error).startswith('IMPLAUSIBLE_HU:'):raise
        from .updated_data import background_qc_view
        view,_=background_qc_view(ct,mask);check_pair(view,mask,config)
    volume=preprocess(ct,mask,config['preprocessing']);volume[1]=(volume[1]>.75).astype(np.float32)
    if not volume[1].any():raise ValueError('Tumor lost during preprocessing')
    if any(np.take(volume[1],[0,volume.shape[i+1]-1],axis=i).any() for i in range(3)):
        raise ValueError('Tumor truncated in model grid')
    values=json.loads(Path(clinical_json).read_text())
    required=list(state['clinical_transformer'].transformers_[0][2])+list(state['clinical_transformer'].transformers_[1][2])
    if state['variant']=='postoperative_ischemia':
        value=values.get('ischemia_time');number=pd.to_numeric(value,errors='coerce')
        values['ischemia_minutes']=number;values['ischemia_status']='measured' if pd.notna(number) else 'not_applicable' if value=='not_applicable' else 'missing'
    row=pd.DataFrame([{k:values.get(k,float('nan')) for k in required}])
    clinical=torch.tensor(state['clinical_transformer'].transform(row),dtype=torch.float32)
    image=torch.from_numpy(volume)[None]
    with tempfile.TemporaryDirectory() as temporary:
        encoder=load_encoder(config['bundle'],Path(temporary)) if state['backbone']=='unest_frozen' else None
        with torch.no_grad():outputs,_=raw_forward(model,state,image,clinical,encoder)
    result={t:{'prediction':CLASSES[t][int(logits.argmax(1))],
                'probabilities':dict(zip(CLASSES[t],logits.softmax(1)[0].tolist()))} for t,logits in outputs.items()}
    subtype=known_subtype or result.get('subtype',{}).get('prediction')
    if 'grade' in result:
        if subtype=='chromophobe':result['grade']={'prediction':None,'probabilities':None,'applicability':'WHO/ISUP grade not applicable to chromophobe RCC'}
        else:result['grade']['applicability']='Conditional on clear-cell or papillary RCC; not applicable to chromophobe RCC'
    return {'analysis_timepoint':'exploratory_postoperative' if state['variant']=='postoperative_ischemia' else 'preoperative',
            'outcomes':result,'research_only':True}
