"""Headless CT orthogonal montages, overlays and tumor point clouds."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib

def montage(ct, mask, output: str, hu=(-160,240)) -> None:
    ct, mask = nib.as_closest_canonical(ct), nib.as_closest_canonical(mask)
    from .preprocessing import align_mask
    mask = align_mask(ct,mask)
    image, labels = np.asarray(ct.dataobj), np.asarray(mask.dataobj)
    points = np.argwhere(labels == 2)
    if not len(points):
        points = np.argwhere(labels > 0)
    center = np.median(points,axis=0).astype(int)
    fig, axes = plt.subplots(2,4,figsize=(16,8))
    for i, axis in enumerate([2,1,0]):
        scan, seg = np.take(image,center[axis],axis=axis).T, np.take(labels,center[axis],axis=axis).T
        for row in range(2):
            axes[row,i].imshow(scan,cmap="gray",vmin=hu[0],vmax=hu[1],origin="lower")
            axes[row,i].set_title(["Axial","Coronal","Sagittal"][i]+(" overlay" if row else ""))
            if row:
                axes[row,i].imshow(np.ma.masked_equal(seg,0),cmap="autumn",alpha=.4,origin="lower",vmin=1,vmax=2)
    x,y,z=center
    axes[0,3].imshow(image[max(0,x-60):x+60,max(0,y-60):y+60,z].T,cmap="gray",vmin=hu[0],vmax=hu[1],origin="lower")
    axes[0,3].set_title("Tumor-centered crop")
    axes[1,3].remove()
    ax=fig.add_subplot(2,4,8,projection="3d")
    sample=points[::max(1,len(points)//4000)]*nib.affines.voxel_sizes(ct.affine)
    ax.scatter(*sample.T,s=1,alpha=.15)
    ax.set_title("Tumor in physical mm")
    for a in axes.flat:
        a.set_axis_off()
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    fig.tight_layout(); fig.savefig(output,dpi=100); plt.close(fig)
