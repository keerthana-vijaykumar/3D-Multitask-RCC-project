"""Run sanity checks, all 20 models, paired comparison and final reporting."""
import argparse
import uuid
from pathlib import Path
from src.config import load_config
from src.clinical_features import TARGETS
from src.trainer import sanity_check,train_fold
from src.comparison import compare
from src.reporting import generate_report
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/config.yaml')
    parser.add_argument('--run-id'); args=parser.parse_args()
    config=load_config(args.config); identifier=args.run_id or 'renal_'+uuid.uuid4().hex[:12]
    sanity_check(config)
    for tasks in [TARGETS,*[[t] for t in TARGETS]]:
        for fold in range(config['training']['folds']):
            train_fold(config,fold,tasks,identifier)
    root=Path(config['output_dir'])/'runs'/identifier
    comparison=root/'comparison'
    compare(root,root,comparison,config['training']['folds'],config['training']['bootstrap_samples'],config['seed'])
    generate_report(config,comparison/'model_comparison.csv')
