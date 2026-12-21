"""Run only the improved stage on finished original runs (same as train_updated --improved-only)."""
import argparse,json,logging
from pathlib import Path
from src.improved_run import load_config,run_improved_stage

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default='configs/improved.yaml');p.add_argument('--no-unest',action='store_true');a=p.parse_args()
    improved=load_config(a.config);original=json.loads(Path(improved['original_config']).read_text())
    Path(improved['output_dir']).mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(Path(improved['output_dir'])/'improved.log')])
    print(run_improved_stage(original,a.config,no_unest=a.no_unest))
