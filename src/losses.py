"""Training-only class weights and configurable weighted task loss."""
import numpy as np
import torch
from torch import nn
from .clinical_features import TARGETS
from .splits import LABELS

def training_weights(records,classes,device):
    result={}
    for task,column in zip(TARGETS,LABELS):
        counts=np.array([(records[column].astype(str)==value).sum() for value in classes[task]],dtype=float)
        # A training-absent class gets neutral weight; no held-out statistics are borrowed.
        weights=np.ones(len(counts),dtype=np.float32)
        present=counts>0
        weights[present]=counts.sum()/(present.sum()*counts[present])
        result[task]=torch.tensor(weights,device=device)
    return result

def multitask_loss(outputs,labels,class_weights,task_weights):
    components={task:nn.functional.cross_entropy(logits,labels[:,TARGETS.index(task)],weight=class_weights[task])
                for task,logits in outputs.items()}
    total=sum(task_weights[TARGETS.index(task)]*loss for task,loss in components.items())
    return total,components
