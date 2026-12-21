"""Generate an evidence report without inventing unrun experimental results."""
import argparse
from src.config import load_config
from src.reporting import generate_report
if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="configs/config.yaml")
    parser.add_argument("--comparison"); args=parser.parse_args()
    print(generate_report(load_config(args.config),args.comparison))
