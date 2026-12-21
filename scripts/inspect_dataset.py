"""Summarize QC artifacts and all clinical columns."""
import argparse
from src.config import load_config
from src.inspection import inspect
if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="configs/config.yaml")
    inspect(load_config(parser.parse_args().config))
