"""Compact 3D residual encoder with global pooling and multimodal fusion."""
import torch
from torch import nn
from .clinical_features import TARGETS

class Residual3D(nn.Module):
    def __init__(self, source: int, channels: int, stride: int):
        super().__init__()
        self.main=nn.Sequential(nn.Conv3d(source,channels,3,stride,padding=1,bias=False),nn.GroupNorm(4,channels),nn.SiLU(),
                                nn.Conv3d(channels,channels,3,padding=1,bias=False),nn.GroupNorm(4,channels))
        self.skip=nn.Conv3d(source,channels,1,stride,bias=False) if source!=channels or stride!=1 else nn.Identity()
        self.activation=nn.SiLU()
    def forward(self,x):
        return self.activation(self.main(x)+self.skip(x))

class RenalModel(nn.Module):
    def __init__(self, clinical_dim: int, class_counts: dict, base: int=16, tasks=None, ablation="multimodal"):
        super().__init__()
        self.tasks=tasks or TARGETS; self.ablation=ablation
        self.imaging=nn.Sequential(Residual3D(2,base,2),Residual3D(base,base*2,2),Residual3D(base*2,base*4,2),
                                   Residual3D(base*4,base*4,2))
        self.pool=nn.AdaptiveAvgPool3d(1)
        self.clinical=nn.Sequential(nn.Linear(clinical_dim,32),nn.SiLU(),nn.Dropout(.2))
        fusion_dim=32 if ablation=="clinical_only" else base*4 if ablation=="imaging_only" else base*4+32
        self.fusion=nn.Sequential(nn.Linear(fusion_dim,128),nn.SiLU(),nn.Dropout(.3))
        self.heads=nn.ModuleDict({task:nn.Linear(128,class_counts[task]) for task in self.tasks})
    def forward(self,image,clinical):
        representations=[]
        if self.ablation!="clinical_only":
            representations.append(self.pool(self.imaging(image)).flatten(1))
        if self.ablation!="imaging_only":
            representations.append(self.clinical(clinical))
        fused=self.fusion(torch.cat(representations,dim=1))
        return {task:head(fused) for task,head in self.heads.items()}
