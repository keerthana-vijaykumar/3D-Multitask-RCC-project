"""Four-task 3D ResNet18, frozen-UNEST probe heads and masked classification losses."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .updated_data import TASKS,CLASSES

class BasicBlock3D(nn.Module):
    def __init__(self,source: int,channels: int,stride: int=1):
        super().__init__()
        self.main=nn.Sequential(nn.Conv3d(source,channels,3,stride,1,bias=False),nn.GroupNorm(8,channels),nn.ReLU(),
                                nn.Conv3d(channels,channels,3,padding=1,bias=False),nn.GroupNorm(8,channels))
        self.skip=nn.Sequential(nn.Conv3d(source,channels,1,stride,bias=False),nn.GroupNorm(8,channels)) if source!=channels or stride!=1 else nn.Identity()
    def forward(self,x):return F.relu(self.main(x)+self.skip(x))

class ResNet18Encoder3D(nn.Module):
    """Standard [2,2,2,2] residual layout, 64/128/256/512 channels, group normalization."""
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv3d(2,64,7,2,3,bias=False),nn.GroupNorm(8,64),nn.ReLU(),nn.MaxPool3d(3,2,1))
        layers=[];previous=64
        for i,channels in enumerate([64,128,256,512]):
            layers.extend([BasicBlock3D(previous,channels,1 if i==0 else 2),BasicBlock3D(channels,channels)])
            previous=channels
        self.layers=nn.Sequential(*layers)
        self.cam_features=None
    def forward(self,x):
        value=self.layers(self.stem(x));self.cam_features=value
        return value.mean(dim=(2,3,4))

class FourTaskModel(nn.Module):
    """Matched clinical/fusion/head design; image backbones have different training roles."""
    def __init__(self,backbone: str,clinical_dim: int,tasks=None,variant='primary',dropout=.2):
        super().__init__();self.tasks=tasks or TASKS;self.backbone_name=backbone;self.variant=variant
        if backbone=='resnet18':
            self.encoder=ResNet18Encoder3D();image_dim=512
        elif backbone=='unest_frozen':
            self.encoder=nn.Identity();image_dim=1920
        elif backbone=='clinical_only':
            self.encoder=nn.Identity();image_dim=0
        else:raise ValueError(f'Unknown backbone: {backbone}')
        self.image_projection=nn.Sequential(nn.Linear(image_dim,128),nn.LayerNorm(128),nn.ReLU(),nn.Dropout(dropout)) if image_dim else None
        self.clinical=nn.Sequential(nn.Linear(clinical_dim,32),nn.ReLU(),nn.Dropout(dropout))
        fusion_dim=(128 if image_dim else 0)+(0 if variant=='imaging_only' else 32)
        self.fusion=nn.Sequential(nn.Linear(fusion_dim,128),nn.ReLU(),nn.Dropout(dropout))
        self.heads=nn.ModuleDict({t:nn.Linear(128,len(CLASSES[t])) for t in self.tasks})
    def forward(self,image,clinical):
        representations=[]
        if self.image_projection is not None:
            representations.append(self.image_projection(self.encoder(image)))
        if self.variant!='imaging_only':representations.append(self.clinical(clinical))
        shared=self.fusion(torch.cat(representations,dim=1))
        return {t:head(shared) for t,head in self.heads.items()}

def training_class_weights(labels: np.ndarray,power=.5,cap=5.) -> dict:
    """Gentle inverse-frequency weights normalized over observed training labels only."""
    result={}
    for column,task in enumerate(TASKS):
        valid=labels[:,column];valid=valid[valid>=0]
        counts=np.bincount(valid,minlength=len(CLASSES[task])).astype(float)
        if len(valid)==0:
            result[task]=torch.ones(len(counts));continue
        present=counts>0;weights=np.ones(len(counts),np.float32)
        weights[present]=(len(valid)/(present.sum()*counts[present]))**power
        weights=np.minimum(weights,cap)
        weights=weights/(weights*counts).sum()*len(valid)
        result[task]=torch.tensor(weights,dtype=torch.float32)
    return result

def masked_loss(outputs: dict,labels: torch.Tensor,weights: dict,denominators: dict,task_weights: dict,
                loss_type='weighted_ce',gamma=1.5):
    """Sum weighted losses over valid patients, normalized over the accumulation window."""
    parts={}
    for task,logits in outputs.items():
        actual=labels[:,TASKS.index(task)];valid=actual>=0
        if not valid.any():parts[task]=logits.sum()*0;continue
        ce=F.cross_entropy(logits[valid],actual[valid],reduction='none')
        if loss_type=='focal':ce=ce*(1-torch.exp(-ce))**gamma
        elif loss_type!='weighted_ce':raise ValueError(f'Unknown loss type: {loss_type}')
        parts[task]=(ce*weights[task].to(logits.device)[actual[valid]]).sum()/max(denominators[task],1)
    return sum(task_weights[t]*v for t,v in parts.items()),parts

def region_embeddings(final: torch.Tensor,fine: torch.Tensor,image: torch.Tensor,guided=True):
    """Tumor/context/global pooling; mask is a separate guidance channel, never another CT phase."""
    values=[]
    for feature in [fine,final]:
        global_pool=feature.mean(dim=(2,3,4))
        if not guided:
            values.extend([global_pool,global_pool,global_pool]);continue
        tumor=(image[:,1:2]>.5).to(feature.dtype)
        context=((image[:,:1]>0)&(image[:,1:2]<=.5)).to(feature.dtype)
        for name,mask in [('tumor',tumor),('context',context)]:
            occupancy=F.adaptive_avg_pool3d(mask,feature.shape[2:]);denom=occupancy.sum(dim=(2,3,4))
            if (denom<=0).any():raise ValueError(f'Empty {name} feature region')
            values.append((feature*occupancy).sum(dim=(2,3,4))/denom)
        values.append(global_pool)
    return torch.cat(values,dim=1)
