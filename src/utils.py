"""Shared helpers: load the config, resolve paths, fix the random seed."""
import os
import random
from pathlib import Path

import numpy as np
import yaml

PROJECT_DIR = Path(__file__).resolve().parent.parent


def load_config(path: str | os.PathLike = PROJECT_DIR / "configs" / "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # turn every relative path into an absolute one inside the project folder
    cfg["paths"] = {k: PROJECT_DIR / v for k, v in cfg["paths"].items()}
    return cfg


def set_seed(seed: int = 42) -> None:
    """Make every source of randomness repeatable (Python, NumPy, PyTorch, CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
