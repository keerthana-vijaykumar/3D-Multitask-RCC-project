"""Refresh the observed-only updated study report, optionally computing bootstrap CIs."""
import argparse,json
from pathlib import Path
from src.updated_report import generate_updated_report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/updated_four_task.yaml');p.add_argument('--bootstrap',action='store_true');a=p.parse_args()
    c=json.loads(Path(a.config).read_text());run=Path(c['output_dir'])/'runs'/c['run_id'];generate_updated_report(c,run,a.bootstrap);print(run/'research_report.md')
