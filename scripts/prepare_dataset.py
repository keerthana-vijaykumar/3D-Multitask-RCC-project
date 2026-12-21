"""Freeze patient folds and optionally populate the volumetric preprocessing cache."""
import argparse
from src.config import load_config
from src.splits import prepare_splits
from src.clinical_features import read_clinical,make_transformer,TARGETS
from src.splits import LABELS
from src.dataset import RenalDataset
if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="configs/config.yaml")
    parser.add_argument("--cache",action="store_true"); args=parser.parse_args()
    config=load_config(args.config); data=prepare_splits(config)
    if args.cache:
        clinical=read_clinical(config["clinical_path"])
        transformer=make_transformer().fit(clinical.set_index("patient_id").loc[data.loc[~data.fold.isin([0,1]),"patient_id"]])
        classes={t:sorted(data[c].astype(str).unique()) for t,c in zip(TARGETS,LABELS)}
        dataset=RenalDataset(data,clinical,transformer,classes,config)
        for i in range(len(dataset)):
            print(dataset[i]["patient_id"],flush=True)
