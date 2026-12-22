"""Seeds, atomic artifacts, hashes and environment provenance."""
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
from pathlib import Path
import numpy as np

def seed_all(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # warn_only: MaxPool3d has no deterministic backward pass on CUDA, so strict mode stops ResNet training.
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False

def write_json(path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False, default=str))
    temporary.replace(path)

def fingerprint(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def environment(config: dict) -> dict:
    import torch
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
            "git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
            "seed": config["seed"], "config": config}
