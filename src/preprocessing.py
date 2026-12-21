"""RAS normalization, physical spacing, tumor/context crop and fixed padded input."""
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to, resample_to_output

def align_mask(ct, mask):
    if ct.shape != mask.shape or not np.allclose(ct.affine, mask.affine, atol=1e-3):
        mask = resample_from_to(mask, (ct.shape, ct.affine), order=0, mode="constant", cval=0)
    return mask

def preprocess(ct, mask, config: dict, ablation: str = "multimodal", return_metadata: bool = False):
    original_shape=list(ct.shape)
    original_affine=ct.affine.tolist()
    ct = nib.as_closest_canonical(ct)
    mask = nib.as_closest_canonical(mask)
    mask = align_mask(ct, mask)
    segmentation = np.asarray(mask.dataobj)
    tumor = segmentation == config["tumor_label"]
    if not tumor.any():
        raise ValueError("EMPTY_TUMOR: configured tumor label absent")
    locations = np.where(tumor)
    low = np.array([a.min() for a in locations])
    high = np.array([a.max()+1 for a in locations])
    spacing = nib.affines.voxel_sizes(ct.affine)
    margin = np.ceil(np.array(config["margin_mm"])/spacing).astype(int)
    start = np.maximum(0, low-margin)
    stop = np.minimum(ct.shape, high+margin)
    slices = tuple(slice(int(a), int(b)) for a,b in zip(start,stop))
    # Crop before interpolation to bound host memory; crop affine preserves physical coordinates.
    ct = ct.slicer[slices]
    mask = mask.slicer[slices]
    ct = resample_to_output(ct, voxel_sizes=config["spacing"], order=1, cval=config["hu_clip"][0])
    mask = resample_from_to(mask, (ct.shape, ct.affine), order=0, cval=0)
    image = np.asarray(ct.dataobj, dtype=np.float32)
    labels = np.asarray(mask.dataobj, dtype=np.uint8)
    if not (labels == config["tumor_label"]).any():
        raise ValueError("EMPTY_TUMOR: tumor lost after spacing normalization")
    # Preserve complete tumor/context crop with isotropic fit into fixed grid, padding the rest.
    target = np.array(config["roi_shape"])
    factor = min(1., float(np.min(target/np.array(image.shape))))
    if factor < 1:
        from scipy.ndimage import zoom
        image = zoom(image, factor, order=1, prefilter=False)
        labels = zoom(labels, factor, order=0, prefilter=False)
    low_hu, high_hu = config["hu_clip"]
    image = (np.clip(image, low_hu, high_hu)-low_hu)/(high_hu-low_hu)
    if ablation == "tumor_roi":
        image = image*(labels == config["tumor_label"])
    guidance = labels.astype(np.float32)/max(config["allowed_labels"])
    if ablation == "ct_only":
        guidance.fill(0)
    result = np.zeros((2, *target), np.float32)
    offsets = (target-np.array(image.shape))//2
    destination = tuple(slice(int(s), int(s+n)) for s,n in zip(offsets,image.shape))
    result[(0,*destination)] = image
    result[(1,*destination)] = guidance
    metadata={"original_shape":original_shape,"original_affine":original_affine,
              "canonical_crop_start":start.tolist(),"canonical_crop_stop":stop.tolist(),
              "resampled_affine":ct.affine.tolist(),"spacing_requested_mm":config["spacing"],
              "fit_scale":factor,"effective_spacing_mm":(np.array(config["spacing"])/factor).tolist(),
              "padding_before":offsets.tolist(),"final_shape":target.tolist(),
              "note":"Large crops are fitted isotropically into the ROI; this records the resulting resolution change."}
    return (result,metadata) if return_metadata else result
