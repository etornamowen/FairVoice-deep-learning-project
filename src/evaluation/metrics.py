"""Classification metrics, per-seed / per-fold summaries and confusion matrices."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                             precision_score, recall_score)

from src.utils.common import EMOTIONS

K = len(EMOTIONS)


def metrics(y, p) -> dict:
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=range(K), zero_division=0)
    return {"accuracy": accuracy_score(y, p),
            "macro_f1": f1_score(y, p, average="macro", labels=range(K), zero_division=0),
            "macro_precision": precision_score(y, p, average="macro", labels=range(K), zero_division=0),
            "macro_recall": recall_score(y, p, average="macro", labels=range(K), zero_division=0),
            "weighted_f1": f1_score(y, p, average="weighted", labels=range(K), zero_division=0),
            "per_class": {e: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]),
                              "support": int(sup[i])} for i, e in enumerate(EMOTIONS)}}


def summarise(preds: pd.DataFrame) -> dict:
    """Pooled OOF metrics per seed, then mean/sd over seeds; fold-level mean/sd as well."""
    per_seed = {int(s): metrics(g.y, g.pred) for s, g in preds.groupby("seed")}
    keys = ["accuracy", "macro_f1", "macro_precision", "macro_recall", "weighted_f1"]
    out = {k: float(np.mean([m[k] for m in per_seed.values()])) for k in keys}
    out.update({f"{k}_sd": float(np.std([m[k] for m in per_seed.values()], ddof=1)) if len(per_seed) > 1 else 0.0
                for k in keys})
    fold = [metrics(g.y, g.pred) for _, g in preds.groupby(["seed", "fold"])]
    out.update({f"{k}_fold_sd": float(np.std([m[k] for m in fold], ddof=1)) for k in ["accuracy", "macro_f1"]})
    out["per_class"] = {e: {m: float(np.mean([ps["per_class"][e][m] for ps in per_seed.values()]))
                            for m in ["precision", "recall", "f1"]} for e in EMOTIONS}
    out["per_seed"] = {s: {k: m[k] for k in keys} for s, m in per_seed.items()}
    out["n_seeds"] = len(per_seed)
    out["n_clips"] = int(preds.groupby("seed").size().iloc[0])
    return out


def confusion(preds: pd.DataFrame, normalise: bool = True) -> np.ndarray:
    cm = sum(confusion_matrix(g.y, g.pred, labels=range(K)) for _, g in preds.groupby("seed")).astype(float)
    return cm / cm.sum(1, keepdims=True) if normalise else cm


def majority_vote(preds: pd.DataFrame) -> pd.DataFrame:
    """Seed-averaged probabilities per clip (used for clip-level error analysis)."""
    pc = [f"p_{e}" for e in EMOTIONS]
    m = preds.groupby("file")[pc + ["y"]].mean().reset_index()
    m["pred"] = m[pc].to_numpy().argmax(1)
    m["conf"] = m[pc].to_numpy().max(1)
    m["y"] = m.y.astype(int)
    return m
