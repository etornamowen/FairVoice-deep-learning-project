"""Shared helpers: paths, configuration, seeding, device selection, logging, JSON I/O."""
from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
EMOTIONS = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
EMOTION_NAMES = {"ANG": "Anger", "DIS": "Disgust", "FEA": "Fear",
                 "HAP": "Happy", "NEU": "Neutral", "SAD": "Sad"}
# crowd-sourced CREMA-D "VoiceVote" letters -> our label codes
VOTE_TO_EMO = {"A": "ANG", "D": "DIS", "F": "FEA", "H": "HAP", "N": "NEU", "S": "SAD"}


def path(*parts: str) -> Path:
    return ROOT.joinpath(*parts)


def load_config(cfg_path: str | Path | None = None) -> dict:
    cfg_path = Path(cfg_path) if cfg_path else path("config", "config.yaml")
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def get_device(pref: str = "auto"):
    import torch
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


_LOGGER: logging.Logger | None = None


def get_logger(name: str = "fairvoice") -> logging.Logger:
    global _LOGGER
    if _LOGGER is None:
        log_dir = path("results", "experiment_logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger("fairvoice")
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        fh = logging.FileHandler(log_dir / "pipeline.log")
        fh.setFormatter(fmt)
        logger.addHandler(sh)
        logger.addHandler(fh)
        logger.propagate = False
        _LOGGER = logger
    return _LOGGER if name == "fairvoice" else _LOGGER.getChild(name)


class _NpEncoder(json.JSONEncoder):
    def default(self, o: Any):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def save_json(obj: Any, p: str | Path) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(obj, f, indent=2, cls=_NpEncoder)


def load_json(p: str | Path) -> Any:
    with open(p) as f:
        return json.load(f)


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0
