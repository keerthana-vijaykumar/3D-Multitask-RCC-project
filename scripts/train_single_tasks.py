"""Run equivalent single-task models using the frozen cohort folds."""
import argparse
from src.config import load_config
from src.clinical_features import TARGETS
from src.trainer import train_fold
if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="configs/config.yaml")
    parser.add_argument("--run-id",required=True); args=parser.parse_args(); config=load_config(args.config)
    for task in TARGETS:
        for fold in range(config["training"]["folds"]):
            train_fold(config,fold,[task],args.run_id)
