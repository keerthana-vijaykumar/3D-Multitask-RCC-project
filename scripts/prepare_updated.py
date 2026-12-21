"""Inspect clinical updates, verify source coding and prepare four-task CT/mask inputs."""
import argparse,json,logging
from pathlib import Path
from src.updated_data import prepare_updated
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default='configs/updated_four_task.yaml');p.add_argument('--refresh',action='store_true',help='Reuse verified passing volumes and retry prior QC failures');a=p.parse_args()
    c=json.loads(Path(a.config).read_text());Path(c['output_dir']).mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(Path(c['output_dir'])/'prepare.log')])
    print('Prepared patients:',len(prepare_updated(c,refresh=a.refresh)))
