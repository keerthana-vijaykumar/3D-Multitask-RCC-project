"""Nested patient-fold training, resume, sanity checks and reproducible checkpointing."""
import copy
import json
import random
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .clinical_features import read_clinical, make_transformer, TARGETS, NUMERIC, CATEGORICAL
from .dataset import RenalDataset
from .models import RenalModel
from .losses import training_weights, multitask_loss
from .splits import prepare_splits, LABELS
from .utils import seed_all, environment, write_json, fingerprint
from .logging_utils import setup_logging, append_metrics
from .evaluator import predict, evaluate_predictions
from .metrics import classification_metrics


def device_for_training():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def make_loader(dataset,config,shuffle=False,generator=None):
    return DataLoader(dataset,batch_size=config["training"]["batch_size"],shuffle=shuffle,
                      num_workers=config["training"]["workers"],generator=generator,pin_memory=torch.cuda.is_available())

def save_checkpoint(path,state):
    temporary=Path(path).with_suffix(".tmp")
    torch.save(state,temporary); temporary.replace(path)

def sanity_check(config):
    seed_all(config["seed"])
    data=prepare_splits(config); clinical=read_clinical(config["clinical_path"])
    classes={t:sorted(data[c].astype(str).unique()) for t,c in zip(TARGETS,LABELS)}
    # Sanity checks use outer fold 0's training pool only; no test images enter optimization.
    subset=data.loc[~data.fold.isin([0,1])].head(2)
    transformer=make_transformer().fit(clinical.set_index("patient_id").loc[subset.patient_id])
    dataset=RenalDataset(subset,clinical,transformer,classes,config,training=False)
    for item in dataset:
        print("SANITY",item["patient_id"],dict(zip(TARGETS,item["labels"].tolist())),
              "clinical",item["clinical"].tolist(),"shape",list(item["image"].shape),flush=True)
        from .dicom_loader import load_pair
        from .visualization import montage
        row=subset.loc[subset.patient_id==item["patient_id"]].iloc[0]
        ct,mask=load_pair(row.arterial_path,row.segmentation_path)
        montage(ct,mask,str(Path(config["output_dir"])/"qc_visualizations"/item["patient_id"]/"sanity.png"))
    batch=next(iter(make_loader(dataset,config)))
    device=device_for_training()
    model=RenalModel(batch["clinical"].shape[1],{t:len(v) for t,v in classes.items()},config["training"]["base_channels"],ablation=config["training"]["ablation"]).to(device)
    model.train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=0)
    weights=training_weights(subset,classes,device)
    image,features,labels=(batch[k].to(device) for k in ["image","clinical","labels"])
    losses=[]
    # Disable dropout so a tiny-subset loss comparison is meaningful.
    for module in model.modules():
        if isinstance(module,torch.nn.Dropout):
            module.p=0
    for step in range(config["training"]["sanity_steps"]):
        optimizer.zero_grad(set_to_none=True)
        total,_=multitask_loss(model(image,features),labels,weights,config["training"]["task_weights"])
        if not torch.isfinite(total):
            raise RuntimeError("Nonfinite sanity loss")
        total.backward(); optimizer.step(); losses.append(float(total.detach()))
        print(f"Sanity step {step+1}: loss={losses[-1]:.5f}",flush=True)
    ratio=losses[-1]/losses[0]
    if ratio>config["training"]["sanity_max_loss_ratio"]:
        raise RuntimeError(f"Tiny-subset overfit failed: loss ratio {ratio:.3f}; full training blocked")
    report={"passed":True,"patients":subset.patient_id.tolist(),"losses":losses,"loss_ratio":ratio,
            "manifest_sha256":fingerprint(Path(config["output_dir"])/"dataset_manifest.csv"),
            "preprocessing":config["preprocessing"],"base_channels":config["training"]["base_channels"],
            "ablation":config["training"]["ablation"],"note":"Automated alignment/overfit checks passed; montages still require expert anatomical review."}
    write_json(Path(config["output_dir"])/"sanity_check.json",report)
    return report

def train_fold(config,fold,tasks,run_id=None,resume=None):
    seed_all(config["seed"]+fold)
    data=prepare_splits(config); out=Path(config["output_dir"])
    sanity=json.loads((out/"sanity_check.json").read_text()) if (out/"sanity_check.json").exists() else {}
    if (not sanity.get("passed") or sanity.get("manifest_sha256")!=fingerprint(out/"dataset_manifest.csv")
        or sanity.get("preprocessing")!=config["preprocessing"] or sanity.get("base_channels")!=config["training"]["base_channels"]
        or sanity.get("ablation")!=config["training"]["ablation"]):
        raise ValueError("Run --sanity-check for this cohort/config before full training")
    if not 0<=fold<config["training"]["folds"]:
        raise ValueError("Fold index outside configured folds")
    validation_fold=(fold+1)%config["training"]["folds"]
    train=data.loc[~data.fold.isin([fold,validation_fold])]
    validation=data.loc[data.fold==validation_fold]; test=data.loc[data.fold==fold]
    classes={t:sorted(data[c].astype(str).unique()) for t,c in zip(TARGETS,LABELS)}
    clinical=read_clinical(config["clinical_path"])
    device=device_for_training()
    checkpoint=torch.load(resume,map_location="cpu",weights_only=False) if resume else None
    if checkpoint:
        if checkpoint["config"]!=config or checkpoint["fold"]!=fold or checkpoint["tasks"]!=tasks or checkpoint["split_sha256"]!=fingerprint(out/"splits.csv"):
            raise ValueError("Resume config, task, fold or split mismatch")
        directory=Path(checkpoint["run_directory"])
        transformer=checkpoint["clinical_transformer"]
    else:
        identifier=run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8]
        if Path(identifier).name!=identifier:
            raise ValueError("run-id must be a plain directory name")
        directory=out/"runs"/identifier/("multitask" if len(tasks)>1 else tasks[0])/f"fold_{fold}"
        if directory.exists():
            raise ValueError(f"Run exists: {directory}; use --resume")
        transformer=make_transformer().fit(clinical.set_index("patient_id").loc[train.patient_id])
    directory.mkdir(parents=True,exist_ok=True)
    logger=setup_logging(directory)
    write_json(directory/"environment.json",environment(config)); write_json(out/"environment.json",environment(config))
    write_json(directory/"config.json",config)
    data.assign(partition=np.where(data.fold==fold,"test",np.where(data.fold==validation_fold,"validation","train"))).to_csv(directory/"splits.csv",index=False)
    train_data=RenalDataset(train,clinical,transformer,classes,config,training=True)
    val_data=RenalDataset(validation,clinical,transformer,classes,config)
    test_data=RenalDataset(test,clinical,transformer,classes,config)
    generator=torch.Generator().manual_seed(config["seed"]+fold)
    train_loader=make_loader(train_data,config,True,generator)
    val_loader=make_loader(val_data,config); test_loader=make_loader(test_data,config)
    clinical_dim=train_data.features.shape[1]
    model=RenalModel(clinical_dim,{t:len(v) for t,v in classes.items()},config["training"]["base_channels"],tasks,config["training"]["ablation"]).to(device)
    write_json(directory/"architecture.json",{"representation":str(model),"parameters":sum(p.numel() for p in model.parameters())})
    optimizer=torch.optim.AdamW(model.parameters(),lr=config["training"]["learning_rate"],weight_decay=config["training"]["weight_decay"])
    scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda" and config["training"]["amp"])
    weights=training_weights(train,classes,device)
    write_json(directory/"class_weights.json",{t:w.tolist() for t,w in weights.items()})
    epoch_start,best,stale=0,-float("inf"),0
    if checkpoint:
        model.load_state_dict(checkpoint["model"]); optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"]); epoch_start=checkpoint["epoch"]+1
        best,stale=checkpoint["best_score"],checkpoint["stale"]
        random.setstate(checkpoint["python_rng"]); np.random.set_state(checkpoint["numpy_rng"])
        torch.set_rng_state(checkpoint["torch_rng"]); generator.set_state(checkpoint["loader_rng"])
        if device.type=="cuda":
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    writer=None
    if config["training"]["tensorboard"]:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer=SummaryWriter(str(directory/"tensorboard"),purge_step=epoch_start)
        except ImportError:
            logger.info("TensorBoard unavailable; CSV and text logging remain active")
    for epoch in range(epoch_start,config["training"]["epochs"]):
        start=time.monotonic(); model.train(); optimizer.zero_grad(set_to_none=True)
        summed={t:0. for t in tasks}; summed["total"]=0.; seen=0
        accumulation=config["training"]["accumulation_steps"]
        for index,batch in enumerate(train_loader):
            try:
                with torch.autocast(device_type=device.type,enabled=scaler.is_enabled()):
                    outputs=model(batch["image"].to(device),batch["clinical"].to(device))
                    total,components=multitask_loss(outputs,batch["labels"].to(device),weights,config["training"]["task_weights"])
                    if not torch.isfinite(total):
                        raise RuntimeError(f"Nonfinite loss for {batch['patient_id']}")
                    window=min(accumulation,len(train_loader)-(index//accumulation)*accumulation)
                    backward_loss=total/window
                scaler.scale(backward_loss).backward()
                if (index+1)%accumulation==0 or index+1==len(train_loader):
                    scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                    scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                size=len(batch["patient_id"]); seen+=size; summed["total"]+=float(total.detach())*size
                for task,loss in components.items():
                    summed[task]+=float(loss.detach())*size
            except torch.OutOfMemoryError:
                logger.exception("OOM patients=%s shape=%s batch=%s roi=%s",batch["patient_id"],list(batch["image"].shape),config["training"]["batch_size"],config["preprocessing"]["roi_shape"])
                raise
        _,y,p=predict(model,val_loader,device)
        metrics={t:classification_metrics(y[:,TARGETS.index(t)],p[t],classes[t]) for t in tasks}
        score=float(np.mean([m["macro_f1"] for m in metrics.values()]))
        improved=score>best
        if improved:
            best=score; stale=0
        else:
            stale+=1
        row={"epoch":epoch,"learning_rate":optimizer.param_groups[0]["lr"],"total_loss":summed["total"]/seen,
             "stage_loss":summed.get(TARGETS[0],0)/seen,"subtype_loss":summed.get(TARGETS[1],0)/seen,
             "necrosis_loss":summed.get(TARGETS[2],0)/seen,"validation_macro_f1":score,
             "validation_metrics":json.dumps(metrics),"gpu_memory_mb":torch.cuda.max_memory_allocated()/2**20 if device.type=="cuda" else 0,
             "epoch_seconds":time.monotonic()-start}
        append_metrics(directory/"training_metrics.csv",row)
        append_metrics(Path(config["log_dir"])/"training_metrics.csv",dict(run=str(directory),**row))
        logger.info("epoch=%s total=%.5f stage=%.5f subtype=%.5f necrosis=%.5f val_macro_f1=%.4f lr=%g seconds=%.1f gpu_mb=%.0f",epoch,row["total_loss"],row["stage_loss"],row["subtype_loss"],row["necrosis_loss"],score,row["learning_rate"],row["epoch_seconds"],row["gpu_memory_mb"])
        with (Path(config["log_dir"])/"training.log").open("a") as log:
            log.write(f"{directory} epoch={epoch} loss={row['total_loss']} val_macro_f1={score}\n")
        if writer:
            for key in ["total_loss","validation_macro_f1","learning_rate"]:
                writer.add_scalar(key,row[key],epoch)
        state={"model":model.state_dict(),"optimizer":optimizer.state_dict(),"scaler":scaler.state_dict(),
               "epoch":epoch,"best_score":best,"stale":stale,"config":config,"fold":fold,"tasks":tasks,
               "classes":classes,"clinical_dim":clinical_dim,"clinical_transformer":transformer,
               "run_directory":str(directory),"split_sha256":fingerprint(out/"splits.csv"),
               "python_rng":random.getstate(),"numpy_rng":np.random.get_state(),"torch_rng":torch.get_rng_state(),
               "loader_rng":generator.get_state(),"cuda_rng":torch.cuda.get_rng_state_all() if device.type=="cuda" else None}
        save_checkpoint(directory/"last_model.pt",state)
        if improved:
            save_checkpoint(directory/"best_model.pt",state)
        if stale>=config["training"]["patience"]:
            break
    if writer:
        writer.close()
    best_state=torch.load(directory/"best_model.pt",map_location=device,weights_only=False)
    model.load_state_dict(best_state["model"])
    ids,y,p=predict(model,test_loader,device)
    evaluate_predictions(ids,y,p,classes,directory/"test",samples=0,seed=config["seed"])
    write_json(directory/"completion.json",{"completed":True,"outer_test_fold":fold,"test_n":len(ids),"selection":"inner-validation mean macro F1"})
    return directory
