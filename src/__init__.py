"""Reproducible arterial renal CT research pipeline."""
import os
import tempfile
from pathlib import Path

# Keep matplotlib's font cache in a writable location on restricted research hosts.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "renal-multitask-matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")
