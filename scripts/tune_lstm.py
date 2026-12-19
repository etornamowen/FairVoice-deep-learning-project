#!/usr/bin/env python
"""LSTM hyperparameter selection on VALIDATION macro-F1 only (seed 0, all 5 folds).

Test folds are never used for selection. The chosen setting is written into config/config.yaml
by hand afterwards; this script records the evidence in results/tables/lstm_tuning.csv."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import Ctx  # noqa: E402
from src.training.experiments import run_cv  # noqa: E402
from src.utils.common import load_config, path  # noqa: E402

CANDIDATES = {
    "T0": {"dropout": 0.3, "weight_decay": 1e-4, "time_mask": 20, "feat_mask": 8},
    "T1": {"dropout": 0.4, "weight_decay": 1e-2, "time_mask": 30, "feat_mask": 16},
    "T2": {"dropout": 0.4, "weight_decay": 1e-2, "time_mask": 30, "feat_mask": 16, "cmn": True},
}

cfg = load_config()
ctx = Ctx(cfg)
rows = []
for tag, ov in CANDIDATES.items():
    name = f"tune_lstm_{tag}"
    run_cv(name, "lstm", ctx.df, ctx.spk, cfg, ctx.inputs("acoustic"), seeds=[0], feature_set="full",
           overrides={**ov, "max_epochs": 30, "patience": 6})
    h = pd.read_csv(path("results", "experiment_logs", f"{name}_history.csv"))
    best = h.groupby("fold").val_f1.max()
    rows.append({"candidate": tag, **{k: str(v) for k, v in ov.items()}, "mean_val_macro_f1": best.mean(),
                 "sd_over_folds": best.std(), "mean_epochs": h.groupby("fold").epoch.max().mean()})
    print(rows[-1], flush=True)
t = pd.DataFrame(rows)
t.to_csv(path("results", "tables", "lstm_tuning.csv"), index=False)
print(t.to_string())
