"""Binary subtype round 04: retrain the original models with a clear-cell vs other subtype head.

Reads configs/binary_subtype_04.yaml and the original run; writes only to outputs/binary_subtype_04.
"""
import argparse
import json
import logging
from pathlib import Path

from src.binary_subtype04 import run


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/binary_subtype_04.yaml')
    a = p.parse_args(argv)
    settings = json.loads(Path(a.config).read_text())
    original = json.loads(Path(settings['original_config']).read_text())
    out = Path(settings['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / 'training.log')])
    run(settings, original)
    print(f'Report: {out / "report.md"}')
    print('ALL DONE')


if __name__ == '__main__':
    main()
