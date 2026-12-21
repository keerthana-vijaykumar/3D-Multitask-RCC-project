"""Conservative paired 3D affine augmentation; no laterality flips."""
import torch
from torch.nn import functional as F

def augment(volume: torch.Tensor, generator=None) -> torch.Tensor:
    angle = (torch.rand(1, generator=generator).item()*2-1)*0.08
    scale = 1+(torch.rand(1, generator=generator).item()*2-1)*0.05
    cosine, sine = __import__("math").cos(angle), __import__("math").sin(angle)
    theta = torch.tensor([[[cosine*scale,-sine*scale,0,0], [sine*scale,cosine*scale,0,0], [0,0,scale,0]]],dtype=volume.dtype)
    theta[:,:,3] = (torch.rand((1,3),generator=generator)*2-1)*0.04
    grid = F.affine_grid(theta, (1,*volume.shape), align_corners=False)
    image = F.grid_sample(volume[None,:1], grid, mode="bilinear", align_corners=False)
    mask = F.grid_sample(volume[None,1:], grid, mode="nearest", align_corners=False)
    image = (image+(torch.rand(1,generator=generator).item()*2-1)*0.03+torch.randn(image.shape,generator=generator)*0.01).clamp(0,1)
    return torch.cat([image,mask],dim=1)[0]
