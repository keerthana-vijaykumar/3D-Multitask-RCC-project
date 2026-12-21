"""Train frozen renal UNEST classification heads in an isolated two-arm experiment."""
import argparse
import json
import logging
import os
from pathlib import Path

from src.frozen_probe import run_probe

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/renal_unest_frozen.yaml')
    parser.add_argument('--run-id',default='renal_unest_frozen_01')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if Path(args.run_id).name!=args.run_id:
        parser.error('Run ID must be a plain directory name')
    config=json.loads(Path(args.config).read_text())
    run=Path(config['run_root'])/args.run_id
    run.parent.mkdir(parents=True,exist_ok=True)
    log=Path(config['log_dir'])/f'{args.run_id}.log'; log.parent.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(),logging.FileHandler(log)])
    import torch
    torch.set_num_threads(config.get('cpu_threads',2))
    run_probe(config,run,args.resume)
