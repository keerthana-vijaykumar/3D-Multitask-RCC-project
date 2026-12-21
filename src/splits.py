"""Fixed patient folds balancing marginal task labels, without rare-class removal."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .utils import write_json

LABELS=["stage_label","subtype_label","necrosis_label"]

def make_folds(manifest: pd.DataFrame, folds: int, seed: int) -> pd.DataFrame:
    data=manifest.loc[manifest.final_eligibility].sort_values("patient_id").copy().reset_index(drop=True)
    if data.patient_id.duplicated().any() or len(data)<folds*2:
        raise ValueError("Unique patient IDs and at least two patients per fold required")
    encodings=[]; warnings=[]
    for c in LABELS:
        counts=data[c].value_counts()
        for value,count in counts.items():
            encodings.append((data[c].astype(str)==str(value)).to_numpy(int))
            if count<folds:
                warnings.append(f"{c}={value}: n={count} < {folds}; some folds necessarily lack this class")
    y=np.stack(encodings,axis=1)
    rng=np.random.default_rng(seed)
    remaining=np.ones(len(data),bool); assignment=np.full(len(data),-1,int)
    target=np.tile(y.sum(axis=0)/folds,(folds,1)); capacity=np.full(folds,len(data)/folds)
    # Greedily allocate the rarest remaining label, breaking ties deterministically from the seed.
    while remaining.any():
        frequencies=y[remaining].sum(axis=0)
        label=int(np.flatnonzero(frequencies==frequencies[frequencies>0].min())[0])
        candidates=np.flatnonzero(remaining & (y[:,label]==1)); rng.shuffle(candidates)
        for index in candidates:
            available=np.flatnonzero(capacity>0)
            deficits=target[available,label]
            choices=available[np.isclose(deficits,deficits.max())]
            choices=choices[np.isclose(capacity[choices],capacity[choices].max())]
            fold=int(rng.choice(choices)); assignment[index]=fold
            capacity[fold]-=1; target[fold]-=y[index]; remaining[index]=False
    data["fold"]=assignment
    data.attrs["warnings"]=warnings
    return data

def prepare_splits(config: dict) -> pd.DataFrame:
    out=Path(config["output_dir"])
    provenance=json.loads((out/"qc_provenance.json").read_text())
    if provenance["partial"]:
        raise ValueError("Full QC required; current manifest is partial")
    from .utils import fingerprint
    if provenance["clinical_sha256"] != fingerprint(config["clinical_path"]):
        raise ValueError("Clinical data changed after QC; rerun QC")
    if provenance["config"]["preprocessing"] != config["preprocessing"] or provenance["config"]["qc"] != config["qc"]:
        raise ValueError("QC/preprocessing config changed; rerun QC")
    manifest=pd.read_csv(out/"dataset_manifest.csv",dtype={c:str for c in LABELS})
    data=make_folds(manifest,config["training"]["folds"],config["seed"])
    path=out/"splits.csv"
    if path.exists():
        previous=pd.read_csv(path,dtype={c:str for c in LABELS})
        if previous[["patient_id","fold"]].to_dict("records") != data[["patient_id","fold"]].to_dict("records"):
            raise ValueError("Existing folds differ; use a separate output directory for a new cohort/seed")
    data.to_csv(path,index=False)
    write_json(out/"split_audit.json",{"seed":config["seed"],"folds":config["training"]["folds"],
               "warnings":data.attrs["warnings"],"method":"greedy iterative marginal multilabel balancing",
               "selection":"outer fold f=test; (f+1) modulo K=validation; remaining folds=train",
               "class_counts":{str(f):{c:data.loc[data.fold==f,c].value_counts().to_dict() for c in LABELS} for f in sorted(data.fold.unique())}})
    mapping=data.set_index("patient_id").fold
    manifest["fold"]=manifest.patient_id.map(mapping).fillna(-1).astype(int)
    manifest.to_csv(out/"dataset_manifest.csv",index=False)
    return data
