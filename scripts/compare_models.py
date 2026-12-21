"""Aggregate complete OOF predictions and compute paired patient bootstrap differences."""
import argparse
from src.comparison import compare
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--multitask-root",required=True); parser.add_argument("--single-root",required=True)
    parser.add_argument("--output",default="outputs/metrics/comparison")
    parser.add_argument("--folds",type=int,default=5); parser.add_argument("--bootstrap-samples",type=int,default=1000)
    args=parser.parse_args(); compare(args.multitask_root,args.single_root,args.output,args.folds,args.bootstrap_samples)
