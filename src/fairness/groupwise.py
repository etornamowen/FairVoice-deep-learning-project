"""Group-wise performance, disparity measures and uncertainty.

Statistical unit = speaker. Clips from one actor are not independent, so all confidence
intervals use a *speaker-cluster* bootstrap (resampling actors within each group) and all
significance tests permute the group attribute *across speakers*.

Disparity measures (for a categorical attribute with groups G):
  accuracy gap        max_g acc_g - min_g acc_g
  macro-F1 gap        max_g F1_g  - min_g F1_g
  worst-group acc     min_g acc_g
  recall (TPR) gap    mean over classes c of (max_g TPR_{g,c} - min_g TPR_{g,c})
                      - the multi-class analogue of the equal-opportunity difference
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.common import EMOTIONS

K = len(EMOTIONS)


def speaker_confusions(preds: pd.DataFrame, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (speaker ids, [S, K, K] confusion counts summed over seeds)."""
    m = preds.merge(df[["file", "speaker"]], on="file")
    spk = np.sort(m.speaker.unique())
    lut = {s: i for i, s in enumerate(spk)}
    C = np.zeros((len(spk), K, K))
    np.add.at(C, (m.speaker.map(lut).to_numpy(), m.y.to_numpy(), m.pred.to_numpy()), 1)
    return spk, C


def cm_metrics(cm: np.ndarray) -> dict:
    tp = np.diag(cm)
    support = cm.sum(1)
    predicted = cm.sum(0)
    rec = np.divide(tp, support, out=np.zeros(K), where=support > 0)
    prec = np.divide(tp, predicted, out=np.zeros(K), where=predicted > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    return {"accuracy": tp.sum() / max(cm.sum(), 1), "macro_f1": f1.mean(), "macro_precision": prec.mean(),
            "macro_recall": rec.mean(), "recall": rec, "f1": f1}


def disparities(group_cms: dict[str, np.ndarray]) -> dict:
    ms = {g: cm_metrics(c) for g, c in group_cms.items()}
    acc = np.array([m["accuracy"] for m in ms.values()])
    f1 = np.array([m["macro_f1"] for m in ms.values()])
    R = np.stack([m["recall"] for m in ms.values()])     # [G, K]
    return {"acc_gap": acc.max() - acc.min(), "f1_gap": f1.max() - f1.min(), "worst_acc": acc.min(),
            "worst_f1": f1.min(), "acc_ratio": acc.min() / acc.max(), "tpr_gap": (R.max(0) - R.min(0)).mean()}


def group_analysis(preds: pd.DataFrame, df: pd.DataFrame, attribute: str, n_boot: int = 2000,
                   n_perm: int = 2000, seed: int = 0, min_speakers: int = 5) -> dict:
    """Per-group metrics with speaker-bootstrap CIs for every group; disparity measures (gaps)
    only over groups with >= min_speakers actors, so a single-actor group cannot define a gap."""
    spk, C = speaker_confusions(preds, df)
    attr = df.groupby("speaker")[attribute].first().reindex(spk).astype(str).to_numpy()
    groups = sorted(np.unique(attr))
    rng = np.random.default_rng(seed)
    n_seeds = preds.seed.nunique()

    comp = [g for g in groups if (attr == g).sum() >= min_speakers]   # groups entering the gaps

    def cms_for(labels, Cs):
        return {g: Cs[labels == g].sum(0) for g in comp}

    point_cms = {g: C[attr == g].sum(0) for g in groups}      # every group, incl. small ones
    rows = []
    boot_metrics = {g: [] for g in groups}
    boot_disp = []
    members = {g: np.where(attr == g)[0] for g in groups}
    for _ in range(n_boot):
        cms = {}
        for g in groups:
            ids = rng.choice(members[g], size=len(members[g]), replace=True)
            cms[g] = C[ids].sum(0)
            boot_metrics[g].append(cm_metrics(cms[g]))
        boot_disp.append(disparities({g: cms[g] for g in comp}))
    for g in groups:
        m = cm_metrics(point_cms[g])
        b_acc = [x["accuracy"] for x in boot_metrics[g]]
        b_f1 = [x["macro_f1"] for x in boot_metrics[g]]
        rows.append({"attribute": attribute, "group": g, "n_speakers": int(len(members[g])),
                     "n_clips": int(point_cms[g].sum() / n_seeds), "accuracy": m["accuracy"],
                     "acc_ci_low": np.percentile(b_acc, 2.5), "acc_ci_high": np.percentile(b_acc, 97.5),
                     "macro_f1": m["macro_f1"], "f1_ci_low": np.percentile(b_f1, 2.5),
                     "f1_ci_high": np.percentile(b_f1, 97.5), "macro_precision": m["macro_precision"],
                     "macro_recall": m["macro_recall"], "in_gap": g in comp,
                     **{f"recall_{e}": m["recall"][i] for i, e in enumerate(EMOTIONS)}})
    point = disparities({g: point_cms[g] for g in comp})
    # permutation test: shuffle the attribute across speakers (keeps group sizes fixed)
    perm = []
    for _ in range(n_perm):
        perm.append(disparities(cms_for(rng.permutation(attr), C)))
    disp = {}
    for k in ["acc_gap", "f1_gap", "tpr_gap", "worst_acc", "worst_f1", "acc_ratio"]:
        bvals = [d[k] for d in boot_disp]
        entry = {"value": point[k], "ci_low": np.percentile(bvals, 2.5), "ci_high": np.percentile(bvals, 97.5)}
        if k.endswith("gap"):
            pv = np.array([d[k] for d in perm])
            entry["p_perm"] = (1 + np.sum(pv >= point[k])) / (1 + n_perm)
            entry["null_mean"] = float(pv.mean())
        disp[k] = entry
    return {"attribute": attribute, "groups": rows, "disparity": disp, "compared_groups": comp}


def speaker_table(preds: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    spk, C = speaker_confusions(preds, df)
    meta = df.groupby("speaker").agg(Sex=("Sex", "first"), Age=("Age", "first"), AgeGroup=("AgeGroup", "first"),
                                     Race=("Race", "first"), Ethnicity=("Ethnicity", "first"),
                                     human_acc=("human_correct", "mean"), n_clips=("file", "size"),
                                     snr_proxy_db=("snr_proxy_db", "median")).reindex(spk)
    rec = [cm_metrics(c) for c in C]
    meta["accuracy"] = [r["accuracy"] for r in rec]
    meta["macro_recall"] = [r["macro_recall"] for r in rec]
    return meta.reset_index()


def bootstrap_diff(spk_a: pd.DataFrame, spk_b: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired speaker-bootstrap CI for the change in accuracy of two variants (same speakers)."""
    rng = np.random.default_rng(seed)
    a, b = spk_a.accuracy.to_numpy(), spk_b.accuracy.to_numpy()
    w = spk_a.n_clips.to_numpy()
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        d.append(np.average(b[i], weights=w[i]) - np.average(a[i], weights=w[i]))
    return {"diff": float(np.average(b, weights=w) - np.average(a, weights=w)),
            "ci_low": float(np.percentile(d, 2.5)), "ci_high": float(np.percentile(d, 97.5))}
