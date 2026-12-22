"""Resumable, masked four-task training with matched folds, views and feature ablations."""
import hashlib,json,logging,random,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset,DataLoader
from .updated_data import TASKS,CLASSES,clinical_transformer,training_volume,prepare_updated
from .updated_models import FourTaskModel,training_class_weights,masked_loss
from .metrics import classification_metrics
from .evaluator import figures
from .utils import seed_all,write_json,fingerprint,environment
from .logging_utils import append_metrics

LOG=logging.getLogger('renal_updated')

class UpdatedDataset(Dataset):
    def __init__(self,records,clinical_values,config,backbone,variant,features=None,training=False,feature_scaler=None):
        self.records=records.reset_index(drop=True);self.clinical=np.asarray(clinical_values,np.float32)
        self.config=config;self.backbone=backbone;self.variant=variant;self.features=features
        self.training=training;self.epoch=0;self.feature_scaler=feature_scaler
    def __len__(self):return len(self.records)
    def __getitem__(self,index):
        row=self.records.iloc[index]
        view=0
        if self.training:
            view=int(hashlib.sha256(f'{self.config["seed"]}:{row.patient_id}:epoch:{self.epoch}'.encode()).hexdigest()[:12],16)%(self.config['train_views']+1)
        if self.backbone=='unest_frozen':
            vector=self.features[index,view,1 if self.variant=='no_mask' else 0]
            image=torch.tensor(self.feature_scaler.transform(vector[None])[0],dtype=torch.float32)
        elif self.backbone=='clinical_only':image=torch.zeros(1)
        else:
            image=training_volume(np.load(row.volume_path),row.patient_id,view,self.config['seed'])
            if self.variant=='no_mask':image[1].zero_()
        return {'patient_id':row.patient_id,'image':image,'clinical':torch.from_numpy(self.clinical[index]),
                'labels':torch.tensor(row[TASKS].to_numpy(dtype=np.int64))}

def make_loaders(records,config,backbone,variant,features,clinical_values,feature_scaler,fold):
    partitions={'train':~records.fold.isin([fold,(fold+1)%config['training']['folds']]),
                'validation':records.fold.eq((fold+1)%config['training']['folds']),'test':records.fold.eq(fold)}
    loaders={};datasets={}
    for part,selected in partitions.items():
        indexes=np.flatnonzero(selected)
        datasets[part]=UpdatedDataset(records.iloc[indexes],clinical_values[indexes],config,backbone,variant,
                       features[indexes] if features is not None else None,part=='train',feature_scaler)
        loaders[part]=DataLoader(datasets[part],batch_size=config['training']['batch_size'],shuffle=part=='train',num_workers=0,
                      generator=torch.Generator().manual_seed(config['seed']+fold))
    return datasets,loaders

@torch.no_grad()
def predictions(model,loader,device):
    model.eval();ids=[];ys=[];probabilities={t:[] for t in model.tasks}
    for batch in loader:
        outputs=model(batch['image'].to(device),batch['clinical'].to(device))
        ids.extend(batch['patient_id']);ys.extend(batch['labels'].tolist())
        for t,logits in outputs.items():probabilities[t].extend(logits.softmax(1).cpu().tolist())
    return ids,np.array(ys),{t:np.array(p) for t,p in probabilities.items()}

def task_metrics(labels,probabilities):
    result={}
    for t,p in probabilities.items():
        y=labels[:,TASKS.index(t)];valid=y>=0
        if not valid.any():
            result[t]={'valid_n':0,'masked_n':len(y),'macro_f1':None,'auroc':None};continue
        metric=classification_metrics(y[valid],p[valid],CLASSES[t])
        metric.update(valid_n=int(valid.sum()),masked_n=int((~valid).sum()))
        if len(CLASSES[t])==2:
            positive=metric['per_class'][CLASSES[t][1]]
            metric.update(positive_class=CLASSES[t][1],positive_auprc=positive['auprc'],sensitivity=positive['recall'],specificity=positive['specificity'])
        result[t]=metric
    return result

def save_state(path,state):
    temporary=path.with_suffix('.tmp');torch.save(state,temporary);temporary.replace(path)

def restore_cuda_rng(state):
    # A CPU run saves no CUDA state. map_location moves saved states to the GPU, but set_rng_state_all needs CPU tensors.
    if state.get('cuda_rng') is not None:torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])

def fit_updated(records,features,config,run,backbone,variant,tasks,fold,resume=False):
    seed_all(config['seed']+fold)
    name='multitask' if len(tasks)>1 else tasks[0];directory=run/backbone/variant/name/f'fold_{fold}'
    split_hash=fingerprint(Path(config['output_dir'])/'splits.csv')
    clinical_hash=fingerprint(config['clinical_path'])
    if (directory/'completion.json').exists():
        if not resume:raise ValueError(f'Run exists: {directory}; use --resume')
        complete=json.loads((directory/'completion.json').read_text())
        if complete['split_sha256']!=split_hash or complete['clinical_sha256']!=clinical_hash:raise ValueError('Completed run provenance changed')
        return
    if directory.exists() and not resume:raise ValueError(f'Run exists: {directory}')
    directory.mkdir(parents=True,exist_ok=True)
    train=~records.fold.isin([fold,(fold+1)%config['training']['folds']])
    transformer=clinical_transformer(variant).fit(records.loc[train])
    clinical_values=transformer.transform(records).astype(np.float32)
    feature_scaler=None
    if backbone=='unest_frozen':
        feature_scaler=StandardScaler().fit(features[train.to_numpy(),0,1 if variant=='no_mask' else 0])
    datasets,loaders=make_loaders(records,config,backbone,variant,features,clinical_values,feature_scaler,fold)
    model=FourTaskModel(backbone,clinical_values.shape[1],tasks,variant,config['training']['dropout'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model.to(device)
    learning_rate=config['training']['learning_rate'] if backbone=='resnet18' else config['training']['head_learning_rate']
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=config['training']['weight_decay'])
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and config['training']['amp'])
    weights=training_class_weights(records.loc[train,TASKS].to_numpy(int),config['training']['class_weight_power'],config['training']['class_weight_cap'])
    weights={t:w.to(device) for t,w in weights.items()}
    start_epoch=0;best=-float('inf');best_nll=float('inf');stale=0
    last=directory/'last_model.pt'
    if last.exists():
        state=torch.load(last,map_location=device,weights_only=False)
        for k,v in [('config',config),('backbone',backbone),('variant',variant),('tasks',tasks),('fold',fold),('split_sha256',split_hash),('clinical_sha256',clinical_hash)]:
            if state[k]!=v:raise ValueError(f'Resume mismatch for {k}')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
        start_epoch=state['epoch']+1;best=state['best'];best_nll=state['best_nll'];stale=state['stale']
        random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng'].cpu())
        loaders['train'].generator.set_state(state['loader_rng'].cpu())
        if device.type=='cuda':restore_cuda_rng(state)
    write_json(directory/'config.json',config)
    write_json(directory/'architecture.json',{'model':str(model),'trainable_parameters':sum(p.numel() for p in model.parameters()),
       'backbone':backbone,'variant':variant,'frozen_encoder_parameters':33952896 if backbone=='unest_frozen' else 0,
       'clinical_features':list(transformer.transformers_[0][2])+list(transformer.transformers_[1][2]),'clinical_feature_dimension':clinical_values.shape[1]})
    write_json(directory/'class_weights.json',{t:w.tolist() for t,w in weights.items()})
    split=records.assign(partition=np.where(records.fold==fold,'test',np.where(records.fold==(fold+1)%config['training']['folds'],'validation','train')))
    split.to_csv(directory/'splits.csv',index=False)
    for epoch in range(start_epoch,config['training']['epochs']):
        if stale>=config['training']['patience']:break
        model.train();datasets['train'].epoch=epoch;optimizer.zero_grad(set_to_none=True)
        begun=time.monotonic();totals={t:0. for t in tasks};counts={t:0 for t in tasks};seen=0
        iterator=iter(loaders['train']);accumulation=config['training']['accumulation_steps']
        while True:
            window=[]
            for _ in range(accumulation):
                try:window.append(next(iterator))
                except StopIteration:break
            if not window:break
            denominators={t:sum(int((b['labels'][:,TASKS.index(t)]>=0).sum()) for b in window) for t in tasks}
            if not any(denominators.values()):
                continue
            optimizer.zero_grad(set_to_none=True)
            for batch in window:
                try:
                    with torch.autocast(device_type=device.type,enabled=scaler.is_enabled()):
                        outputs=model(batch['image'].to(device),batch['clinical'].to(device))
                        loss,parts=masked_loss(outputs,batch['labels'].to(device),weights,denominators,
                                config['training']['task_weights'],config['training']['loss'],config['training']['focal_gamma'])
                    if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss: {batch["patient_id"]}')
                    scaler.scale(loss).backward();seen+=len(batch['patient_id'])
                    for t,value in parts.items():
                        totals[t]+=float(value.detach())*denominators[t]
                        counts[t]+=int((batch['labels'][:,TASKS.index(t)]>=0).sum())
                except torch.OutOfMemoryError:
                    LOG.exception('OOM %s patients=%s shape=%s',directory,batch['patient_id'],list(batch['image'].shape));raise
            scaler.unscale_(optimizer);nn_parameters=[p for p in model.parameters() if p.grad is not None]
            torch.nn.utils.clip_grad_norm_(nn_parameters,5.);scaler.step(optimizer);scaler.update()
        _,labels,p=predictions(model,loaders['validation'],device);metrics=task_metrics(labels,p)
        observed=[v for v in metrics.values() if v['macro_f1'] is not None]
        score=float(np.mean([v['macro_f1'] for v in observed]));nll=float(np.mean([v['log_loss'] for v in observed]))
        improved=score>best+1e-12 or (abs(score-best)<1e-12 and nll<best_nll-1e-8)
        if improved:best,best_nll,stale=score,nll,0
        else:stale+=1
        losses={t:totals[t]/max(counts[t],1) for t in tasks}
        row={'epoch':epoch,'learning_rate':learning_rate,'total_loss':sum(config['training']['task_weights'][t]*v for t,v in losses.items()),
             **{f'{t}_loss':losses.get(t,0) for t in TASKS},'validation_macro_f1':score,'validation_nll':nll,
             'validation_metrics':json.dumps(metrics),'epoch_seconds':time.monotonic()-begun,
             'gpu_memory_mb':torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else 0}
        append_metrics(directory/'training_metrics.csv',row)
        LOG.info('TRAIN %s/%s/%s fold=%s epoch=%s loss=%.4f val_macro_f1=%.4f seconds=%.1f',backbone,variant,name,fold,epoch,row['total_loss'],score,row['epoch_seconds'])
        state={'model_type':'updated_four_task','model':model.state_dict(),'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),
           'epoch':epoch,'best':best,'best_nll':best_nll,'stale':stale,'config':config,'backbone':backbone,'variant':variant,
           'tasks':tasks,'fold':fold,'clinical_dim':clinical_values.shape[1],'clinical_transformer':transformer,'feature_scaler':feature_scaler,
           'classes':CLASSES,'split_sha256':split_hash,'clinical_sha256':clinical_hash,'run_directory':str(directory),
           'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
           'loader_rng':loaders['train'].generator.get_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None}
        save_state(last,state)
        if improved:save_state(directory/'best_model.pt',state)
    state=torch.load(directory/'best_model.pt',map_location=device,weights_only=False);model.load_state_dict(state['model'])
    ids,labels,probabilities=predictions(model,loaders['test'],device)
    result=task_metrics(labels,probabilities)
    test=directory/'test';test.mkdir(exist_ok=True)
    write_json(test/'metrics.json',result)
    write_json(test/'predictions.json',{'patient_ids':ids,'labels':labels.tolist(),'probabilities':{t:p.tolist() for t,p in probabilities.items()},'classes':CLASSES,'tasks':TASKS})
    for task,p in probabilities.items():
        valid=labels[:,TASKS.index(task)]>=0
        if valid.any():figures(labels[valid,TASKS.index(task)],p[valid],CLASSES[task],test/task)
    import matplotlib.pyplot as plt
    history=pd.read_csv(directory/'training_metrics.csv');fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot(history.epoch,history.total_loss);axes[0].set_title('Training masked loss')
    axes[1].plot(history.epoch,history.validation_macro_f1);axes[1].set_title('Validation macro F1')
    fig.tight_layout();fig.savefig(directory/'training_curves.png');plt.close(fig)
    write_json(directory/'completion.json',{'complete':True,'backbone':backbone,'variant':variant,'tasks':tasks,'fold':fold,
       'split_sha256':split_hash,'clinical_sha256':clinical_hash,'valid_task_counts':{t:result[t]['valid_n'] for t in tasks}})

def smoke_test(records,features,config,run):
    """Real-data forward/backward and small-subset optimization for both architectures."""
    seed_all(config['seed']);training=records.loc[~records.fold.isin([0,1])]
    sample=training.head(2);indexes=sample.index.to_numpy()
    transform=clinical_transformer('primary').fit(sample);c=torch.tensor(transform.transform(sample),dtype=torch.float32)
    y=torch.tensor(sample[TASKS].to_numpy(int));weights=training_class_weights(y.numpy())
    den={t:int((y[:,TASKS.index(t)]>=0).sum()) for t in TASKS};results={}
    for backbone in ['unest_frozen','resnet18']:
        model=FourTaskModel(backbone,c.shape[1],dropout=0)
        if backbone=='unest_frozen':
            scaler=StandardScaler().fit(features[indexes,0,0]);x=torch.tensor(scaler.transform(features[indexes,0,0]),dtype=torch.float32)
        else:x=torch.stack([torch.from_numpy(np.load(p)) for p in sample.volume_path])
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=0);losses=[];start=time.monotonic()
        for step in range(12):
            model.train();optimizer.zero_grad(set_to_none=True);outputs=model(x,c)
            loss,_=masked_loss(outputs,y,weights,den,config['training']['task_weights'])
            if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite {backbone} smoke loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();losses.append(float(loss.detach()))
        if losses[-1]>losses[0]*.8:raise RuntimeError(f'{backbone} failed tiny-subset overfit: {losses}')
        results[backbone]={'losses':losses,'seconds':time.monotonic()-start,'input_shape':list(x.shape),'trainable_parameters':sum(p.numel() for p in model.parameters())}
        LOG.info('SMOKE %s loss %.4f -> %.4f seconds=%.1f',backbone,losses[0],losses[-1],results[backbone]['seconds'])
        del model,optimizer,x
    write_json(run/'sanity_check.json',{'passed':True,'patients':sample.patient_id.tolist(),'labels':y.tolist(),'results':results})

def plan(config):
    jobs=[];k=config['training']['folds']
    # Both primary models and fair single-task comparators are queued before secondary analyses.
    for tasks in [TASKS,*[[t] for t in TASKS]]:
        for backbone in config['models']:
            for fold in range(k):jobs.append((backbone,'primary',tasks,fold))
    for fold in range(k):jobs.append(('clinical_only','primary',TASKS,fold))
    for variant in config['variants']:
        if variant=='primary':continue
        for backbone in config['models']:
            for fold in range(k):jobs.append((backbone,variant,TASKS,fold))
    return jobs

def execute_suite(config,resume=False):
    from .updated_features import extract_updated_features
    from .updated_report import generate_updated_report
    out=Path(config['output_dir']);run=out/'runs'/config['run_id']
    if run.exists() and not resume:raise ValueError(f'Run exists: {run}; use --resume')
    run.mkdir(parents=True,exist_ok=True)
    old=Path('outputs/runs/renal_main_01/comparison/model_comparison.csv')
    previous_hash=fingerprint(old) if old.exists() else None
    historical_paths=[old,Path('outputs/probes/renal_unest_frozen_01/loss_normalization_comparison.csv')]
    historical_hashes={str(p):fingerprint(p) for p in historical_paths if p.exists()}
    configpath=run/'config.json'
    if configpath.exists() and json.loads(configpath.read_text())!=config:raise ValueError('Run configuration changed')
    write_json(configpath,config);write_json(run/'environment.json',environment(config))
    write_json(run/'historical_artifact_hashes.json',historical_hashes)
    def status(stage,**more):write_json(run/'status.json',{'stage':stage,**more})
    try:
        status('preparing_cohort');records=prepare_updated(config)
        status('extracting_frozen_features');features,feature_hash=extract_updated_features(records,config)
        status('sanity_checks');smoke_test(records,features,config,run)
        jobs=plan(config)
        write_json(run/'experiment_plan.json',{'planned_fold_runs':len(jobs),'jobs':[{'backbone':b,'variant':v,'tasks':t,'fold':f} for b,v,t,f in jobs],
          'historical_comparison_sha256':previous_hash,'clinical_sha256':fingerprint(config['clinical_path']),
          'feature_hash':feature_hash,'budget':'Same maximum epochs, folds, early stopping, optimizer family, deterministic augmentation views and tuning rule. Encoder training roles and compute cost differ.'})
        generate_updated_report(config,run,bootstrap=False)
        for number,(backbone,variant,tasks,fold) in enumerate(jobs):
            status('training',job=number+1,total=len(jobs),backbone=backbone,variant=variant,tasks=tasks,fold=fold)
            fit_updated(records,features,config,run,backbone,variant,tasks,fold,resume)
            if len(tasks)>1 and fold==0 and variant=='primary':
                try:
                    from .updated_explain import explain_checkpoint
                    explain_checkpoint(str(run/backbone/variant/'multitask/fold_0/best_model.pt'),records.loc[records.fold==0].iloc[0],config,run/'explainability'/backbone)
                except Exception as exc:
                    LOG.exception('Explainability failed for %s',backbone)
                    write_json(run/'explainability'/f'{backbone}_failure.json',{'error':str(exc),'type':type(exc).__name__})
            if number%5==4:generate_updated_report(config,run,bootstrap=False)
        status('evaluating_and_reporting');generate_updated_report(config,run,bootstrap=True)
        if previous_hash and fingerprint(old)!=previous_hash:raise RuntimeError('Historical run was modified')
        if any(fingerprint(p)!=digest for p,digest in historical_hashes.items()):raise RuntimeError('Historical comparison artifact changed')
        status('complete',completed_fold_runs=len(jobs))
        generate_updated_report(config,run,bootstrap=False)
    except Exception as exc:
        status('failed',error_type=type(exc).__name__,message=str(exc));LOG.exception('Updated suite failed; resolve and --resume');raise
