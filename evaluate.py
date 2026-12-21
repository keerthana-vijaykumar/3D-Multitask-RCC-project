"""Re-evaluate a checkpoint only on its recorded outer test patients."""
import argparse
from pathlib import Path
import pandas as pd
from src.inference import restore
from src.clinical_features import read_clinical
from src.dataset import RenalDataset
from src.trainer import make_loader
from src.evaluator import predict,evaluate_predictions
from src.utils import fingerprint

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--output",default="outputs/metrics/evaluation"); args=parser.parse_args()
    model,state=restore(args.checkpoint); config=state["config"]
    if fingerprint(Path(config["output_dir"])/"splits.csv")!=state["split_sha256"]:
        raise ValueError("Current split artifact differs from checkpoint")
    data=pd.read_csv(Path(state["run_directory"])/"splits.csv",dtype={"stage_label":str,"subtype_label":str,"necrosis_label":str})
    data=data.loc[data.partition=="test"]
    dataset=RenalDataset(data,read_clinical(config["clinical_path"]),state["clinical_transformer"],state["classes"],config)
    ids,y,p=predict(model,make_loader(dataset,config),"cpu")
    evaluate_predictions(ids,y,p,state["classes"],args.output,config["training"]["bootstrap_samples"],config["seed"])
