"""Frozen UNEST features at 1 mm from overlapping 96^3 tiles that cover the whole tumor.

The updated pipeline fits each crop into one 96^3 grid at 2 mm, shrinking large
tumors. Here the CT stays at the 1 mm spacing UNEST was pretrained on, and
enough overlapping tiles are placed to cover the tumor plus a context margin.
Encoder features are pooled separately over the tumor and over a shell of
surrounding tissue; each voxel is weighted by 1/(number of tiles covering it),
so overlaps are not counted twice.
"""
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch.nn import functional as F

from .tumor_features import resample_pair
from .utils import fingerprint, write_json

LOG = logging.getLogger('renal_improved')

DEFAULTS = {'spacing_mm': 1.0, 'tile': 96, 'stride': 64, 'context_mm': 16.0, 'surround_mm': 10.0,
            'crop_margin_mm': 40.0}


def axis_starts(low: int, high: int, tile: int, stride: int) -> list[int]:
    """Tile start positions covering [low, high) on one axis, consecutive gaps <= stride."""
    extent = high - low
    if extent <= tile:
        return [low + extent // 2 - tile // 2]
    count = int(np.ceil((extent - tile) / stride)) + 1
    return [int(round(x)) for x in np.linspace(low, high - tile, count)]


def tile_origins(region: np.ndarray, tile: int, stride: int) -> list[tuple[int, int, int]]:
    """Origins of tile^3 boxes whose union covers every True voxel of region."""
    points = np.argwhere(region)
    low, high = points.min(0), points.max(0) + 1
    axes = [axis_starts(int(a), int(b), tile, stride) for a, b in zip(low, high)]
    return [(x, y, z) for x in axes[0] for y in axes[1] for z in axes[2]]


def _window(array: np.ndarray, origin, tile: int, fill) -> np.ndarray:
    """tile^3 window at origin; parts outside the array are filled, never resized."""
    out = np.full((tile,) * 3, fill, dtype=array.dtype)
    src, dst = [], []
    for o, n in zip(origin, array.shape):
        a, b = max(o, 0), min(o + tile, n)
        src.append(slice(a, b))
        dst.append(slice(a - o, b - o))
    if all(s.stop > s.start for s in src):
        out[tuple(dst)] = array[tuple(src)]
    return out


def pooled_features(encoder, ct: np.ndarray, labels: np.ndarray, hu_clip, config: dict | None = None,
                    tumor_label: int = 2, device='cpu') -> np.ndarray:
    """Tumor and surroundings embeddings: [tumor_fine, tumor_final, around_fine, around_final]."""
    cfg = {**DEFAULTS, **(config or {})}
    s, tile = float(cfg['spacing_mm']), int(cfg['tile'])
    tumor = labels == tumor_label
    if not tumor.any():
        raise ValueError('EMPTY_TUMOR')
    distance = ndimage.distance_transform_edt(~tumor, sampling=s)
    around = (~tumor) & (distance <= cfg['surround_mm']) & (ct > hu_clip[0])
    region = (~tumor & (distance <= cfg['context_mm'])) | tumor
    origins = tile_origins(region, tile, int(cfg['stride']))
    coverage = np.zeros(ct.shape, np.float32)
    for origin in origins:
        idx = tuple(slice(max(o, 0), min(o + tile, n)) for o, n in zip(origin, ct.shape))
        coverage[idx] += 1
    if (coverage[tumor] == 0).any():
        raise RuntimeError('Tiles do not cover the whole tumor')
    weight = np.divide(1.0, coverage, out=np.zeros_like(coverage), where=coverage > 0)
    image = (np.clip(ct, *hu_clip) - hu_clip[0]) / (hu_clip[1] - hu_clip[0])
    masks = {'tumor': tumor * weight, 'around': around * weight}
    sums, weights = {}, {}
    for origin in origins:
        x = torch.from_numpy(_window(image.astype(np.float32), origin, tile, 0.))[None, None].to(device)
        with torch.inference_mode():
            final, hidden = encoder(x)
        for level, fmap in (('fine', hidden[1]), ('final', final)):
            fmap = fmap.float()
            for name, mask in masks.items():
                m = torch.from_numpy(_window(mask.astype(np.float32), origin, tile, 0.))[None, None].to(device)
                occupancy = F.adaptive_avg_pool3d(m, fmap.shape[2:])
                key = (name, level)
                sums[key] = sums.get(key, 0) + (fmap * occupancy).sum(dim=(2, 3, 4))[0].cpu().double()
                weights[key] = weights.get(key, 0) + float(occupancy.sum())
    parts = []
    for name in ('tumor', 'around'):
        for level in ('fine', 'final'):
            if weights[(name, level)] <= 0:
                raise RuntimeError(f'Empty {name} region at feature pooling')
            parts.append((sums[(name, level)] / weights[(name, level)]).numpy())
    return np.concatenate(parts).astype(np.float32)


def extract_unest_features(records, improved: dict, original: dict, out: Path, encoder=None,
                           loader=None, checkpoint_sha='') -> tuple[list[str], np.ndarray]:
    """Per-patient cached tile-pooled features. Stops and names the patient on any failure."""
    cfg = {**DEFAULTS, **improved.get('unest', {})}
    if loader is None:
        from .dicom_loader import load_pair as loader
    if encoder is None:
        from .frozen_features import load_encoder
        encoder = load_encoder(original['bundle'], out)
        checkpoint_sha = json.loads((out / 'checkpoint_load_audit.json').read_text())['checkpoint_sha256']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    encoder = encoder.to(device)
    prep = original['preprocessing']
    schema = {'unest': cfg, 'hu_clip': prep['hu_clip'], 'tumor_label': prep['tumor_label'], 'checkpoint': checkpoint_sha,
              'code': [fingerprint(Path(__file__)), fingerprint(Path(__file__).with_name('tumor_features.py'))]}
    key = hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()[:16]
    cache = out / 'unest_cache'
    cache.mkdir(parents=True, exist_ok=True)
    ids, vectors = [], []
    for number, row in enumerate(records.itertuples(index=False)):
        path = cache / f'{row.patient_id}_{key}.npz'
        try:
            if path.exists():
                with np.load(path, allow_pickle=False) as data:
                    vector = data['features']
            else:
                started = time.monotonic()
                ct, mask = loader(str(row.arterial_path), str(row.segmentation_path))
                image, labels = resample_pair(ct, mask, {'spacing_mm': cfg['spacing_mm'],
                                                         'crop_margin_mm': cfg['crop_margin_mm'],
                                                         'tumor_label': prep['tumor_label']})
                vector = pooled_features(encoder, image, labels, prep['hu_clip'], cfg, prep['tumor_label'], device)
                temporary = path.with_suffix('.tmp')
                with temporary.open('wb') as handle:
                    np.savez_compressed(handle, features=vector)
                temporary.replace(path)
                LOG.info('IMPROVED UNEST %s/%s %s seconds=%.1f', number + 1, len(records), row.patient_id,
                         time.monotonic() - started)
            if not np.isfinite(vector).all():
                raise ValueError('non-finite features')
        except Exception as exc:
            raise RuntimeError(f'UNEST feature extraction failed for patient {row.patient_id}: {exc}') from exc
        ids.append(row.patient_id)
        vectors.append(vector)
    matrix = np.stack(vectors)
    write_json(out / 'unest_feature_manifest.json', {'schema': schema, 'key': key, 'shape': list(matrix.shape),
                                                     'patient_ids': ids})
    return ids, matrix
