"""Configuration loading with portable relative paths."""
import json
from pathlib import Path

def load_config(path: str = "configs/config.yaml") -> dict:
    text = Path(path).read_text()
    try:
        config = json.loads(text)  # JSON is a strict subset of YAML.
    except json.JSONDecodeError:
        import yaml
        config = yaml.safe_load(text)
    if config["training"]["folds"] < 3:
        raise ValueError("At least three folds required for independent outer and inner validation")
    training=config["training"]
    for name in ["epochs","batch_size","accumulation_steps","patience","sanity_steps"]:
        if not isinstance(training[name],int) or training[name] < 1:
            raise ValueError(f"training.{name} must be a positive integer")
    if training["base_channels"] < 4 or training["base_channels"] % 4:
        raise ValueError("base_channels must be a positive multiple of four for group normalization")
    if training["ablation"] not in ["multimodal","imaging_only","clinical_only","ct_only","tumor_roi"]:
        raise ValueError("Unknown ablation")
    if len(training["task_weights"]) != 3 or min(training["task_weights"]) <= 0:
        raise ValueError("Three positive task weights required")
    preprocessing=config["preprocessing"]
    for name in ["spacing","roi_shape","margin_mm"]:
        if len(preprocessing[name]) != 3 or min(preprocessing[name]) <= 0:
            raise ValueError(f"preprocessing.{name} must contain three positive values")
    if preprocessing["hu_clip"][0] >= preprocessing["hu_clip"][1]:
        raise ValueError("HU clipping range must be increasing")
    return config
