"""Human and machine-readable run monitoring."""
import csv
import logging
from pathlib import Path

def setup_logging(directory):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    logger=logging.getLogger("renal_training"); logger.setLevel(logging.INFO)
    for handler in logger.handlers[:]:
        handler.close(); logger.removeHandler(handler)
    for handler in [logging.StreamHandler(),logging.FileHandler(directory/"training.log")]:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s")); logger.addHandler(handler)
    return logger

def append_metrics(path,row):
    path=Path(path); exists=path.exists()
    with path.open("a",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
