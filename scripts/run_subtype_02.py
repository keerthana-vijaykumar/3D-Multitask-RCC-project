"""Subtype round 02: enhancement features and nested subtype models (configs/subtype_02.yaml).

Reads the finished original runs and outputs/improved_01 and writes only to outputs/subtype_02.
"""
import argparse
import json
import logging
from pathlib import Path

from src.subtype02 import run


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/subtype_02.yaml')
    a = p.parse_args(argv)
    config = json.loads(Path(a.config).read_text())
    original = json.loads(Path(config['original_config']).read_text())
    improved = json.loads(Path(config['improved_config']).read_text())
    out = Path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / 'subtype_02.log')])
    run(config, original, improved)
    print(f'Report: {out / "report.md"}')


if __name__ == '__main__':
    main()
