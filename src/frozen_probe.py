"""Frozen-UNEST multimodal head training with paired loss-normalization experiments."""
import hashlib
import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from .clinical_features import TARGETS, read_clinical, make_transformer
from .evaluator import evaluate_predictions
from .frozen_features import extract_features
from .logging_utils import append_metrics
from .losses import training_weights
from .metrics import classification_metrics, bootstrap, scalar_metrics, SUMMARY
from .splits import LABELS
from .utils import seed_all, write_json, fingerprint, environment

LOG=logging.getLogger('renal_probe')

class FrozenFusionHeads(nn.Module):
    """Trainable projection, clinical embedding and task heads; no image encoder parameters."""
    def __init__(self, feature_dim: int, clinical_dim: int, classes: dict, tasks: list[str], dropout: float=.2):
        super().__init__(); self.tasks=tasks
        self.imaging=nn.Sequential(nn.Linear(feature_dim,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(dropout))
        self.clinical=nn.Sequential(nn.Linear(clinical_dim,16),nn.SiLU())
        self.fusion=nn.Sequential(nn.Linear(80,64),nn.SiLU(),nn.Dropout(dropout))
        self.heads=nn.ModuleDict({t:nn.Linear(64,len(classes[t])) for t in tasks})
    def forward(self,features: torch.Tensor,clinical: torch.Tensor) -> dict[str,torch.Tensor]:
        value=self.fusion(torch.cat([self.imaging(features),self.clinical(clinical)],dim=1))
        return {t:h(value) for t,h in self.heads.items()}

def probe_loss(outputs: dict, labels: torch.Tensor, weights: dict, normalizers: dict,
               mode: str, task_weights: list[float]) -> tuple[torch.Tensor,dict]:
    """Compare batch-weight normalization against fixed training-population normalization."""
    components={}
    for task,logits in outputs.items():
        actual=labels[:,TARGETS.index(task)]
        raw=nn.functional.cross_entropy(logits,actual,reduction='none')
        weighted=raw*weights[task][actual]
        if mode=='microbatch_mean':
            components[task]=weighted.sum()/weights[task][actual].sum()
        elif mode=='fixed_mean':
            components[task]=weighted.mean()/normalizers[task]
        else:
            raise ValueError(f'Unknown loss normalization: {mode}')
    total=sum(task_weights[TARGETS.index(t)]*loss for t,loss in components.items())
    return total,components

def cohort(config: dict) -> pd.DataFrame:
    """Read and validate frozen folds without rewriting original cohort artifacts."""
    source=Path(config['cohort_dir']); provenance=json.loads((source/'qc_provenance.json').read_text())
    if provenance['partial'] or provenance['clinical_sha256']!=fingerprint(config['clinical_path']):
        raise ValueError('Full, unchanged clinical/QC provenance required')
    data=pd.read_csv(source/'splits.csv',dtype={c:str for c in LABELS})
    manifest=pd.read_csv(source/'dataset_manifest.csv',dtype={c:str for c in LABELS})
    eligible=manifest.loc[manifest.final_eligibility].set_index('patient_id')
    if data.patient_id.duplicated().any() or set(data.patient_id)!=set(eligible.index):
        raise ValueError('Frozen split cohort differs from eligible QC cohort')
    for row in data.itertuples(index=False):
        original=eligible.loc[row.patient_id]
        for name in [*LABELS,'arterial_path','segmentation_path','fold']:
            if getattr(row,name)!=original[name]:
                raise ValueError(f'Frozen split/manifest mismatch {row.patient_id}: {name}')
    if set(data.fold)!=set(range(config['training']['folds'])):
        raise ValueError('Configured fold count differs from original splits')
    return data.sort_values('patient_id').reset_index(drop=True)

def normalizers_for_training(records, classes, weights) -> dict:
    """Fixed expected class weight computed strictly from training labels."""
    result={}
    for task,column in zip(TARGETS,LABELS):
        indexes=torch.tensor([classes[task].index(v) for v in records[column]],dtype=torch.long)
        result[task]=weights[task][indexes].mean()
    return result

@torch.no_grad()
def predict_heads(model: nn.Module,features: torch.Tensor,clinical: torch.Tensor) -> dict:
    model.eval()
    return {t:logits.softmax(1).cpu().numpy() for t,logits in model(features,clinical).items()}

def atomic_checkpoint(path: Path,state: dict) -> None:
    temporary=path.with_suffix('.tmp'); torch.save(state,temporary); temporary.replace(path)

def head_sanity(features: np.ndarray,records,clinical,classes,config: dict,run: Path) -> None:
    """Overfit a tiny subset from fold 0's training pool; encoder stays external and frozen."""
    seed_all(config['seed']); indexes=np.flatnonzero(~records.fold.isin([0,1]))[:4]
    rows=records.iloc[indexes]
    clinical_transformer=make_transformer().fit(clinical.loc[rows.patient_id])
    clinical_tensor=torch.tensor(clinical_transformer.transform(clinical.loc[rows.patient_id]),dtype=torch.float32)
    feature_scaler=StandardScaler().fit(features[indexes])
    image_tensor=torch.tensor(feature_scaler.transform(features[indexes]),dtype=torch.float32)
    y=torch.tensor([[classes[t].index(v) for t,v in zip(TARGETS,values)] for values in rows[LABELS].values],dtype=torch.long)
    model=FrozenFusionHeads(features.shape[1],clinical_tensor.shape[1],classes,TARGETS,dropout=0)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=0)
    weights=training_weights(rows,classes,'cpu'); normalizers=normalizers_for_training(rows,classes,weights)
    losses=[]
    for step in range(60):
        model.train(); optimizer.zero_grad(set_to_none=True)
        total,_=probe_loss(model(image_tensor,clinical_tensor),y,weights,normalizers,'fixed_mean',[1.,1.,1.])
        if not torch.isfinite(total):
            raise RuntimeError('Nonfinite frozen-head sanity loss')
        total.backward(); optimizer.step(); losses.append(float(total.detach()))
    if losses[-1]>losses[0]*.2:
        raise RuntimeError(f'Frozen-head tiny-subset sanity failed: {losses[0]} -> {losses[-1]}')
    write_json(run/'sanity_check.json',{'passed':True,'patients':rows.patient_id.tolist(),'losses':losses,
               'encoder_parameters_optimized':0,'tiny_subset_source':'fold_0 training pool only'})
    LOG.info('SANITY passed: loss %.6f -> %.6f; encoder remained frozen',losses[0],losses[-1])

def fit_fold(features: np.ndarray,records,clinical,classes,config: dict,run: Path,
             mode: str,fold: int,tasks: list[str],feature_hash: str,resume: bool=False) -> None:
    """Fit one patient fold with train-only transforms and resumable head checkpoints."""
    seed_all(config['seed']+fold)
    model_name='multitask' if len(tasks)>1 else tasks[0]
    directory=run/mode/model_name/f'fold_{fold}'
    split_hash=fingerprint(Path(config['cohort_dir'])/'splits.csv')
    run_config=json.loads(json.dumps(config)); run_config['loss_normalization']=mode
    if (directory/'completion.json').exists():
        if not resume:
            raise ValueError(f'Completed run exists: {directory}')
        completion=json.loads((directory/'completion.json').read_text())
        if completion['feature_hash']!=feature_hash or completion['split_sha256']!=split_hash:
            raise ValueError(f'Completed run fingerprint mismatch: {directory}')
        return
    if directory.exists() and not resume:
        raise ValueError(f'Run exists: {directory}; use --resume')
    directory.mkdir(parents=True,exist_ok=True)
    partition=np.where(records.fold==fold,'test',np.where(records.fold==(fold+1)%config['training']['folds'],'validation','train'))
    split=records.assign(partition=partition)
    split.to_csv(directory/'splits.csv',index=False)
    train=np.flatnonzero(partition=='train'); val=np.flatnonzero(partition=='validation'); test=np.flatnonzero(partition=='test')
    clinical_transformer=make_transformer().fit(clinical.loc[records.iloc[train].patient_id])
    feature_scaler=StandardScaler().fit(features[train])
    x=torch.tensor(feature_scaler.transform(features),dtype=torch.float32)
    c=torch.tensor(clinical_transformer.transform(clinical.loc[records.patient_id]),dtype=torch.float32)
    y=torch.tensor([[classes[t].index(v) for t,v in zip(TARGETS,values)] for values in records[LABELS].values],dtype=torch.long)
    weights=training_weights(records.iloc[train],classes,'cpu')
    normalizers=normalizers_for_training(records.iloc[train],classes,weights)
    model=FrozenFusionHeads(features.shape[1],c.shape[1],classes,tasks,config['training']['dropout'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['training']['learning_rate'],weight_decay=config['training']['weight_decay'])
    generator=torch.Generator().manual_seed(config['seed']+fold)
    start_epoch=0; best=-float('inf'); best_nll=float('inf'); stale=0
    checkpoint=directory/'last_model.pt'
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if state['config']!=run_config or state['tasks']!=tasks or state['fold']!=fold or state['feature_hash']!=feature_hash or state['split_sha256']!=split_hash:
            raise ValueError(f'Resume mismatch: {directory}')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        start_epoch=state['epoch']+1; best=state['best_score']; best_nll=state['best_nll']; stale=state['stale']
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng']); torch.set_rng_state(state['torch_rng']); generator.set_state(state['loader_rng'])
    write_json(directory/'config.json',run_config)
    write_json(directory/'class_weights.json',{t:w.tolist() for t,w in weights.items()})
    write_json(directory/'loss_normalizers.json',{t:float(v) for t,v in normalizers.items()})
    write_json(directory/'architecture.json',{'model':str(model),'trainable_parameters':sum(p.numel() for p in model.parameters()),
               'encoder_trainable_parameters':0,'feature_count':features.shape[1],'checkpoint_audit':'../../../checkpoint_load_audit.json'})
    task_weights=config['training']['task_weights']
    for epoch in range(start_epoch,config['training']['epochs']):
        if stale>=config['training']['patience']:
            break
        started=time.monotonic(); model.train()
        order=train[torch.randperm(len(train),generator=generator).numpy()]
        batch_size=config['training']['batch_size']; accumulation=config['training']['accumulation_steps']
        epoch_loss=0.; component_sums={t:0. for t in tasks}
        # Accumulate full windows. Fixed_mean is normalized over actual patients,
        # including the final partial microbatch; legacy mode preserves batch means.
        for offset in range(0,len(order),batch_size*accumulation):
            window=order[offset:offset+batch_size*accumulation]
            microbatches=[window[i:i+batch_size] for i in range(0,len(window),batch_size)]
            optimizer.zero_grad(set_to_none=True)
            for indexes in microbatches:
                outputs=model(x[indexes],c[indexes])
                total,components=probe_loss(outputs,y[indexes],weights,normalizers,mode,task_weights)
                if not torch.isfinite(total):
                    raise RuntimeError(f'Nonfinite loss: {directory} patients={records.iloc[indexes].patient_id.tolist()}')
                factor=len(indexes)/len(window) if mode=='fixed_mean' else 1/len(microbatches)
                (total*factor).backward()
                epoch_loss+=float(total.detach())*len(indexes)
                for t,loss in components.items():
                    component_sums[t]+=float(loss.detach())*len(indexes)
            nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
        p=predict_heads(model,x[val],c[val])
        metrics={t:classification_metrics(y[val,TARGETS.index(t)].numpy(),p[t],classes[t]) for t in tasks}
        score=float(np.mean([m['macro_f1'] for m in metrics.values()]))
        nll=float(np.mean([m['log_loss'] for m in metrics.values()]))
        improved=score>best+1e-12 or (abs(score-best)<=1e-12 and nll<best_nll-1e-8)
        if improved:
            best,best_nll,stale=score,nll,0
        else:
            stale+=1
        row={'epoch':epoch,'learning_rate':optimizer.param_groups[0]['lr'],'total_loss':epoch_loss/len(train),
             'stage_loss':component_sums.get(TARGETS[0],0)/len(train),'subtype_loss':component_sums.get(TARGETS[1],0)/len(train),
             'necrosis_loss':component_sums.get(TARGETS[2],0)/len(train),'validation_macro_f1':score,
             'validation_nll':nll,'validation_metrics':json.dumps(metrics),'epoch_seconds':time.monotonic()-started}
        append_metrics(directory/'training_metrics.csv',row)
        state={'model_type':'frozen_unest_heads','model':model.state_dict(),'optimizer':optimizer.state_dict(),
            'epoch':epoch,'best_score':best,'best_nll':best_nll,'stale':stale,'config':run_config,'tasks':tasks,'fold':fold,
            'classes':classes,'clinical_dim':c.shape[1],'feature_dim':features.shape[1],
            'clinical_transformer':clinical_transformer,'feature_scaler':feature_scaler,
            'feature_hash':feature_hash,'split_sha256':split_hash,'run_directory':str(directory),
            'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'loader_rng':generator.get_state()}
        atomic_checkpoint(checkpoint,state)
        if improved:
            atomic_checkpoint(directory/'best_model.pt',state)
        LOG.info('TRAIN %s %s fold=%s epoch=%s loss=%.5f val_macro_f1=%.4f val_nll=%.4f',mode,model_name,fold,epoch,row['total_loss'],score,nll)
    best_state=torch.load(directory/'best_model.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(best_state['model'])
    p=predict_heads(model,x[test],c[test])
    evaluate_predictions(records.iloc[test].patient_id.tolist(),y[test].numpy(),p,classes,directory/'test',samples=0,seed=config['seed'])
    write_json(directory/'completion.json',{'completed':True,'outer_test_fold':fold,'test_n':len(test),'feature_hash':feature_hash,
               'split_sha256':split_hash,'selection':'validation macro F1; validation unweighted NLL tie-breaker'})


def run_probe(config: dict,run: Path,resume: bool=False) -> None:
    """Extract once, sanity-check heads, train both normalization arms and compare tasks."""
    from .comparison import compare, aggregate
    if run.exists() and not resume:
        raise ValueError(f'Run exists: {run}; choose a new run ID or --resume')
    run.mkdir(parents=True,exist_ok=True)
    config_path=run/'config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=config:
        raise ValueError('Run config differs; use a new run ID')
    write_json(config_path,config)
    write_json(run/'environment.json',environment(config))
    root_cohort=cohort(config)
    root_cohort.to_csv(run/'cohort.csv',index=False)
    original=Path(config['cohort_dir'])/'runs/renal_main_01/comparison/model_comparison.csv'
    preserved_hash=fingerprint(original) if original.exists() else None
    write_json(run/'experiment_design.json',{'frozen_encoder':True,'modes':config['modes'],'patients':len(root_cohort),
        'original_split_sha256':fingerprint(Path(config['cohort_dir'])/'splits.csv'),
        'original_comparison_sha256':preserved_hash,'augmentations':'No stochastic image augmentation in frozen feature probe; head dropout only.',
        'scope':'Frozen pretrained representations and head loss normalization; not a causal pretraining-vs-scratch comparison.',
        'exploratory':True,'preprocessing':'New arterial-only RAS crop/cache at nominal 1-mm spacing; large crops fit to 96 cubed with effective spacing recorded.'})
    def status(stage,**details):
        write_json(run/'status.json',dict(stage=stage,**details))
    try:
        status('extracting_features',patients=len(root_cohort))
        features,ids,feature_hash=extract_features(root_cohort,config,run)
        if ids!=root_cohort.patient_id.tolist():
            raise ValueError('Feature/clinical patient order differs')
        clinical=read_clinical(config['clinical_path']).set_index('patient_id')
        for task,column in zip(TARGETS,LABELS):
            if clinical.loc[ids,task].tolist()!=root_cohort[column].tolist():
                raise ValueError(f'Clinical labels changed: {task}')
        classes={t:sorted(root_cohort[c].unique()) for t,c in zip(TARGETS,LABELS)}
        head_sanity(features,root_cohort,clinical,classes,config,run)
        for mode in config['modes']:
            for tasks in [TARGETS,*[[t] for t in TARGETS]]:
                for fold in range(config['training']['folds']):
                    status('training_heads',mode=mode,tasks=tasks,fold=fold)
                    fit_fold(features,root_cohort,clinical,classes,config,run,mode,fold,tasks,feature_hash,resume)
            status('comparing_multitask_single_task',mode=mode)
            compare(run/mode,run/mode,run/mode/'comparison',config['training']['folds'],config['training']['bootstrap_samples'],config['seed'])
        if len(config['modes'])==2:
            status('comparing_loss_normalization')
            rows=[]
            for model_name in ['multitask',*TARGETS]:
                for task in TARGETS if model_name=='multitask' else [model_name]:
                    a=aggregate(run/'fixed_mean'/model_name,task,config['training']['folds'])
                    b=aggregate(run/'microbatch_mean'/model_name,task,config['training']['folds'])
                    if a[0]!=b[0] or not np.array_equal(a[1],b[1]) or a[3]!=b[3]:
                        raise ValueError('Loss-arm comparison mismatch')
                    actual=a[1][:,TARGETS.index(task)]
                    ci=bootstrap(actual,a[2],b[2],config['training']['bootstrap_samples'],config['seed'])
                    first,second=scalar_metrics(actual,a[2]),scalar_metrics(actual,b[2])
                    for metric in SUMMARY:
                        rows.append({'model':model_name,'task':task,'metric':metric,'fixed_mean':first[metric],
                            'microbatch_mean':second[metric],'difference':first[metric]-second[metric],
                            'ci_lower':ci[metric]['lower'],'ci_upper':ci[metric]['upper'],'valid_bootstraps':ci[metric]['valid_replicates']})
            pd.DataFrame(rows).to_csv(run/'loss_normalization_comparison.csv',index=False)
        if preserved_hash and fingerprint(original)!=preserved_hash:
            raise RuntimeError('Original experiment changed while probe was running')
        status('complete',completed_fold_runs=len(config['modes'])*4*config['training']['folds'])
        (run/'report.md').write_text('# Frozen renal UNEST probe\n\nAll requested fold runs completed. See each loss arm\'s comparison/model_comparison.csv and loss_normalization_comparison.csv for paired differences.\n\nThe pretrained encoder was frozen; only fusion/projection and task heads were optimized. Clinical and feature statistics and class weights were fitted on training patients only. No stochastic image augmentation was used in this frozen-feature pilot. This exploratory study does not establish an independent pretraining effect or clinical utility. Rare histologies remain data-limited.\n')
    except Exception as exc:
        status('failed',error_type=type(exc).__name__,message=str(exc))
        LOG.exception('Frozen probe failed; use --resume after resolving the logged issue')
        raise
