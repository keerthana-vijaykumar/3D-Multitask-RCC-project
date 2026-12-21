"""Checkpoint restoration and inference using saved training-only feature transforms."""
import json
from pathlib import Path
import pandas as pd
import torch
from .models import RenalModel
from .clinical_features import NUMERIC,CATEGORICAL
from .dicom_loader import load_pair
from .preprocessing import preprocess,align_mask
from .qc import check_pair

def restore(checkpoint: str,device="cpu"):
    # Only load trusted local checkpoints; torch checkpoints contain Python objects.
    state=torch.load(checkpoint,map_location=device,weights_only=False)
    model=RenalModel(state["clinical_dim"],{t:len(v) for t,v in state["classes"].items()},
                     state["config"]["training"]["base_channels"],state["tasks"],state["config"]["training"]["ablation"]).to(device)
    model.load_state_dict(state["model"]); model.eval()
    return model,state

def prepare_input(arterial,segmentation,clinical,state):
    ct,mask=load_pair(arterial,segmentation)
    # Inference never trusts geometry solely because files were supplied.
    check_pair(ct,mask,state["config"])
    values=json.loads(Path(clinical).read_text()) if isinstance(clinical,(str,Path)) else clinical
    covariates=pd.DataFrame([{k:values.get(k,float("nan")) for k in NUMERIC+CATEGORICAL}])
    features=state["clinical_transformer"].transform(covariates)
    image=preprocess(ct,mask,state["config"]["preprocessing"],state["config"]["training"]["ablation"])
    return torch.from_numpy(image)[None],torch.tensor(features,dtype=torch.float32)

@torch.no_grad()
def infer(arterial,segmentation,clinical,checkpoint):
    model,state=restore(checkpoint)
    image,features=prepare_input(arterial,segmentation,clinical,state)
    outputs=model(image,features)
    return {task:{"prediction":state["classes"][task][int(logits.argmax(1))],
                  "probabilities":dict(zip(state["classes"][task],logits.softmax(1)[0].tolist()))}
            for task,logits in outputs.items()}
