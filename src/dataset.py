"""Patient dataset and deterministic disk cache; augmentation is training-only."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from .preprocessing import preprocess
from .dicom_loader import load_pair, LOAD_ERRORS
from .augmentation import augment
from .clinical_features import TARGETS
from .splits import LABELS

class RenalDataset(Dataset):
    def __init__(self, records, clinical, transformer, classes, config, training=False):
        self.records=records.reset_index(drop=True)
        self.clinical=clinical.set_index("patient_id")
        self.transformer=transformer; self.classes=classes; self.config=config; self.training=training
        self.ablation=config["training"]["ablation"]
        self.cache=Path(config["output_dir"])/"preprocessed"; self.cache.mkdir(parents=True,exist_ok=True)
        rows=self.clinical.loc[self.records.patient_id]
        self.features=transformer.transform(rows).astype(np.float32)

    def __len__(self):
        return len(self.records)

    def __getitem__(self,index):
        row=self.records.iloc[index]
        try:
            if self.ablation=="clinical_only":
                image=torch.zeros((2,8,8,8),dtype=torch.float32)
            else:
                paths=[Path(row.arterial_path),Path(row.segmentation_path)]
                source=[(str(p.resolve()),p.stat().st_size,p.stat().st_mtime_ns) for p in paths]
                key=hashlib.sha256(json.dumps([source,self.config["preprocessing"],self.ablation],sort_keys=True).encode()).hexdigest()
                cache=self.cache/f"{row.patient_id}_{key}.npy"
                if not cache.exists():
                    ct,mask=load_pair(str(paths[0]),str(paths[1]))
                    volume,metadata=preprocess(ct,mask,self.config["preprocessing"],self.ablation,return_metadata=True)
                    from .utils import write_json
                    write_json(cache.with_suffix(".json"),dict(patient_id=row.patient_id,sources=source,**metadata))
                    temporary=cache.with_suffix(".tmp")
                    with temporary.open("wb") as handle:
                        np.save(handle,volume)
                    temporary.replace(cache)
                image=torch.from_numpy(np.load(cache))
                if self.training:
                    image=augment(image)
            clinical=torch.from_numpy(self.features[index])
            labels=torch.tensor([self.classes[t].index(str(row[c])) for t,c in zip(TARGETS,LABELS)],dtype=torch.long)
            return {"patient_id":row.patient_id,"image":image,"clinical":clinical,"labels":labels}
        except LOAD_ERRORS as exc:
            # Do not drop patients in a dataloader; doing so changes predefined folds.
            import logging
            logging.getLogger("renal_training").exception("Dataset failure for %s: %s",row.patient_id,exc)
            raise RuntimeError(f"Dataset failure patient={row.patient_id} arterial={row.arterial_path}: {exc}") from exc
