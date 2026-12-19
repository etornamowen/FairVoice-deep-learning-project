"""Fairness-mitigation building blocks.

* reweigh_kc     - Kamiran & Calders (2012) reweighing: w(g,y) = P(g)P(y) / P(g,y).
                   Makes the (group, label) joint distribution of the weighted training set
                   factorise, so the label is no longer statistically tied to group membership.
* group_balance  - w(g,y) proportional to 1 / n(g,y): every (group, class) cell contributes equally
                   to the loss, which up-weights under-represented groups *and* classes.
* groupdro       - Group DRO (Sagawa et al., 2020): minimise the worst-group expected loss via
                   exponentiated-gradient weights over groups (implemented in trainer.fit).

Group membership is only used at *training* time. The deployed model receives audio only, so no
protected attribute is needed at inference.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def group_ids(df: pd.DataFrame, attribute: str, with_class: bool = False) -> tuple[np.ndarray, int]:
    key = df[attribute].astype(str)
    if with_class:
        key = key + "|" + df.label.astype(str)
    cats = sorted(key.unique())
    lut = {c: i for i, c in enumerate(cats)}
    return key.map(lut).to_numpy().astype(np.int64), len(cats)


def sample_weights(g: np.ndarray, y: np.ndarray, method: str) -> np.ndarray:
    n = len(y)
    w = np.ones(n, dtype=np.float64)
    if method == "reweigh_kc":
        pg = {k: np.mean(g == k) for k in np.unique(g)}
        py = {k: np.mean(y == k) for k in np.unique(y)}
        for gi in np.unique(g):
            for yi in np.unique(y):
                m = (g == gi) & (y == yi)
                if m.any():
                    w[m] = pg[gi] * py[yi] / m.mean()
    elif method == "group_balance":
        for gi in np.unique(g):
            for yi in np.unique(y):
                m = (g == gi) & (y == yi)
                if m.any():
                    w[m] = 1.0 / m.sum()
    else:
        raise ValueError(method)
    return (w / w.mean()).astype(np.float32)
