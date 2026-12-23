"""Subtype round 05 (final): non-contrast and late scans (configs/subtype_05.yaml).

Reads the finished original run, outputs/improved_01 and outputs/subtype_02 and writes only to outputs/subtype_05.
"""
import argparse
import json
import logging
from pathlib import Path

from src.subtype05 import run


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/subtype_05.yaml')
    a = p.parse_args(argv)
    config = json.loads(Path(a.config).read_text())
    original = json.loads(Path(config['original_config']).read_text())
    improved = json.loads(Path(config['improved_config']).read_text())
    subtype02 = json.loads(Path(config['subtype02_config']).read_text())
    out = Path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / 'subtype_05.log')])
    summary = run(config, original, improved, subtype02)
    print(f'Report: {out / "report.md"}')
    print('ALL DONE', 'ADOPT new model' if summary['adopt'] else 'KEEP subtype_02')


if __name__ == '__main__':
    main()
