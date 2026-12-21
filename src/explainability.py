"""Optional 3D input saliency, saved with spatial context and mask overlay."""
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .inference import restore,prepare_input

def saliency(arterial,segmentation,clinical,checkpoint,task,output,target_class=None):
    model,state=restore(checkpoint)
    if state["config"]["training"]["ablation"]=="clinical_only":
        raise ValueError("Imaging saliency is undefined for clinical-only model")
    image,features=prepare_input(arterial,segmentation,clinical,state); image.requires_grad_(True)
    logits=model(image,features)[task]
    target_class=int(logits.argmax()) if target_class is None else target_class
    logits[0,target_class].backward()
    heat=image.grad[0,0].abs().detach().numpy(); heat/=max(float(heat.max()),1e-12)
    path=Path(output); path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/"saliency.npz",saliency=heat,image=image.detach().numpy()[0],
                        class_name=state["classes"][task][target_class],
                        coordinates="model crop grid; not original patient voxel coordinates")
    z=int(np.argmax((image[0,1].detach().numpy()>0).sum(axis=(0,1))))
    fig,ax=plt.subplots(); ax.imshow(image[0,0,:,:,z].detach().numpy().T,cmap="gray",origin="lower")
    ax.imshow(heat[:,:,z].T,cmap="hot",alpha=.5,origin="lower")
    mask=image[0,1,:,:,z].detach().numpy().T
    if mask.max()>0:
        ax.contour(mask,levels=[.25,.75],colors=["cyan","lime"])
    fig.savefig(path/"overlay.png"); plt.close(fig)
