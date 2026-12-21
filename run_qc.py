"""Run full primary and fallback image QC and clinical audit."""
import argparse
import logging
from pathlib import Path
from src.config import load_config
from src.qc import run_qc
from src.inspection import inspect

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/config.yaml")
    parser.add_argument("--limit",type=int,help="Debug only; output is marked partial and training refuses it")
    args=parser.parse_args(); config=load_config(args.config)
    Path(config["log_dir"]).mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,handlers=[logging.StreamHandler(),logging.FileHandler(Path(config["log_dir"])/"qc.log")])
    run_qc(config,args.limit); inspect(config)
