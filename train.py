"""Train one fold, all outer folds, or run mandatory pretraining sanity checks."""
import argparse
import uuid
from src.config import load_config
from src.clinical_features import TARGETS
from src.trainer import train_fold,sanity_check

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/config.yaml")
    parser.add_argument("--task",choices=["multitask",*TARGETS],default="multitask")
    parser.add_argument("--fold",type=int,default=0)
    parser.add_argument("--all-folds",action="store_true")
    parser.add_argument("--sanity-check","--debug",action="store_true")
    parser.add_argument("--resume")
    parser.add_argument("--run-id")
    args=parser.parse_args(); config=load_config(args.config)
    if args.sanity_check:
        sanity_check(config)
    else:
        if args.resume and args.all_folds:
            parser.error("Resume one fold at a time")
        tasks=TARGETS if args.task=="multitask" else [args.task]
        identifier=args.run_id or "renal_"+uuid.uuid4().hex[:12]
        for fold in range(config["training"]["folds"]) if args.all_folds else [args.fold]:
            print(train_fold(config,fold,tasks,identifier,args.resume))
