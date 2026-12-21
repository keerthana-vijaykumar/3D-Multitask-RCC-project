"""Run both updated four-task approaches, matched single-task models and ablations."""
import argparse,json,logging
from pathlib import Path
import torch
from src.updated_train import execute_suite
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default='configs/updated_four_task.yaml');p.add_argument('--resume',action='store_true');a=p.parse_args()
    c=json.loads(Path(a.config).read_text());torch.set_num_threads(c.get('cpu_threads',2))
    out=Path(c['output_dir']);out.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(out/'training.log')])
    execute_suite(c,a.resume)
