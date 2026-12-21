"""Run both updated four-task approaches, matched single-task models and ablations, then the improved stage."""
import argparse,json,logging
from pathlib import Path
import torch
from src.updated_train import execute_suite

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default='configs/updated_four_task.yaml');p.add_argument('--resume',action='store_true')
    stage=p.add_mutually_exclusive_group()
    stage.add_argument('--improved-only',action='store_true',help='Skip the original training; run the improved stage on finished runs')
    stage.add_argument('--skip-improved',action='store_true',help='Original behaviour: train the original suite only')
    p.add_argument('--improved-config',default='configs/improved.yaml');p.add_argument('--no-unest',action='store_true',help='Improved stage without UNEST features')
    a=p.parse_args(argv)
    c=json.loads(Path(a.config).read_text());torch.set_num_threads(c.get('cpu_threads',2))
    out=Path(c['output_dir']);out.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(out/'training.log')])
    if not a.improved_only:execute_suite(c,a.resume)
    if a.skip_improved:return
    from src.improved_run import run_improved_stage
    run_improved_stage(c,a.improved_config,no_unest=a.no_unest)

if __name__=='__main__':main()
