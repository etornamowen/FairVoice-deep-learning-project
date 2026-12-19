"""Experiments 1-3: metrics, model comparison, curves, confusion matrices, efficiency, ablations."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from src.evaluation.metrics import confusion, summarise
from src.fairness.groupwise import cm_metrics, speaker_confusions
from src.utils.common import EMOTION_NAMES, EMOTIONS, load_json, path, save_json
from src.utils.plotting import MODEL_COLORS, SERIES, SEQ_CMAP, TEXT2, plt, save


def paired_speaker_bootstrap(pa: pd.DataFrame, pb: pd.DataFrame, df: pd.DataFrame, n_boot=2000, seed=0) -> dict:
    """CI for metric(b) - metric(a), resampling speakers (both models evaluated on identical clips)."""
    sa, Ca = speaker_confusions(pa, df)
    sb, Cb = speaker_confusions(pb, df)
    assert (sa == sb).all()
    rng = np.random.default_rng(seed)
    pt = {k: cm_metrics(Cb.sum(0))[k] - cm_metrics(Ca.sum(0))[k] for k in ["accuracy", "macro_f1"]}
    bs = {k: [] for k in pt}
    for _ in range(n_boot):
        i = rng.integers(0, len(sa), len(sa))
        ma, mb = cm_metrics(Ca[i].sum(0)), cm_metrics(Cb[i].sum(0))
        for k in pt:
            bs[k].append(mb[k] - ma[k])
    return {k: {"diff": float(pt[k]), "ci_low": float(np.percentile(bs[k], 2.5)),
                "ci_high": float(np.percentile(bs[k], 97.5)),
                "p_two_sided": float(min(1.0, 2 * min(np.mean(np.array(bs[k]) <= 0), np.mean(np.array(bs[k]) >= 0))))}
            for k in pt}


def _latency(ctx, name: str, kind: str, n: int = 30) -> dict:
    """Batch-1 CPU latency of the full audio->prediction path (feature/embedding extraction included)."""
    from src.data.crema_d import load_audio
    from src.features.acoustic import FEATURE_SETS, extract_from_wave
    from src.training.experiments import load_model, lstm_input
    df = ctx.df
    m, st = load_model(path("checkpoints", name, "fold0_seed0.pt"))
    files = df.sample(n, random_state=0)
    waves = [load_audio(path(p), ctx.cfg) for p in files.path]
    times, feat_times = [], []
    if kind == "lstm":
        for w in waves:
            t0 = time.perf_counter()
            full, logmel = extract_from_wave(w, ctx.cfg)
            x = torch.from_numpy(lstm_input(full, st, logmel))[None]
            t1 = time.perf_counter()
            with torch.no_grad():
                m(x, torch.tensor([x.shape[1]]))
            times.append(time.perf_counter() - t0); feat_times.append(t1 - t0)
        size_params = sum(p.numel() for p in m.parameters())
    else:
        from src.features.embeddings import FrozenEncoder
        enc = FrozenEncoder(ctx.cfg["transformer"]["backbones"][st.get("backbone", name.split("_")[0])],
                            device=torch.device("cpu"))
        enc([waves[0]])                                         # warm-up
        for w in waves:
            t0 = time.perf_counter()
            e = enc([w])
            t1 = time.perf_counter()
            with torch.no_grad():
                m(torch.from_numpy(e))
            times.append(time.perf_counter() - t0); feat_times.append(t1 - t0)
        size_params = sum(p.numel() for p in m.parameters()) + enc.n_params
    return {"latency_ms_median": 1000 * float(np.median(times)), "latency_ms_mean": 1000 * float(np.mean(times)),
            "frontend_ms_median": 1000 * float(np.median(feat_times)),
            "mean_clip_seconds": float(np.mean([len(w) / 16000 for w in waves])),
            "total_params_inference": int(size_params)}


def evaluate_all(ctx, main: dict, ablations: dict, display: dict):
    df = ctx.df
    res = {}
    for name in list(main) + list(ablations):
        p = path("results", "predictions", f"{name}.csv")
        if not p.exists():
            continue
        preds = pd.read_csv(p)
        s = summarise(preds)
        run = load_json(path("results", "metrics", f"{name}_run.json"))
        s.update({"trainable_params": run["trainable_params"], "train_seconds_total": run["train_seconds_total"],
                  "n_runs": len(run["seeds"]) * len(run["folds"])})
        hist = pd.read_csv(path("results", "experiment_logs", f"{name}_history.csv"))
        s["mean_epochs"] = float(hist.groupby(["seed", "fold"]).epoch.max().mean())
        s["val_f1_best_mean"] = float(hist.groupby(["seed", "fold"]).val_f1.max().mean())
        res[name] = s
    # efficiency for the main models
    for name, (kind, _, _) in main.items():
        if name in res:
            res[name]["efficiency"] = _latency(ctx, name, kind)
    # paired comparisons between main models (seed-pooled)
    comps = {}
    names = [n for n in main if n in res]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            comps[f"{b}_minus_{a}"] = paired_speaker_bootstrap(ctx.preds(a), ctx.preds(b), df)
    save_json({"models": res, "paired_comparisons": comps}, path("results", "metrics", "model_metrics.json"))

    # ---- tables
    rows = []
    for name, s in res.items():
        rows.append({"variant": name, "accuracy": s["accuracy"], "accuracy_sd": s["accuracy_sd"],
                     "macro_f1": s["macro_f1"], "macro_f1_sd": s["macro_f1_sd"], "macro_precision": s["macro_precision"],
                     "macro_recall": s["macro_recall"], "weighted_f1": s["weighted_f1"],
                     "fold_sd_acc": s["accuracy_fold_sd"], "seeds": s["n_seeds"], "params": s["trainable_params"],
                     "train_min": s["train_seconds_total"] / 60, "epochs": s["mean_epochs"]})
    tab = pd.DataFrame(rows)
    tab.to_csv(path("results", "tables", "model_comparison.csv"), index=False)
    pc = pd.DataFrame({display.get(n, n): {e: res[n]["per_class"][e]["f1"] for e in EMOTIONS} for n in names})
    pc.to_csv(path("results", "tables", "per_class_f1.csv"))

    # ---- confusion matrices
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.3))
    for ax, n in zip(np.atleast_1d(axes), names):
        cm = confusion(ctx.preds(n))
        im = ax.imshow(cm, cmap=SEQ_CMAP, vmin=0, vmax=1)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "#191919")
        ax.set_xticks(range(6), EMOTIONS, fontsize=7); ax.set_yticks(range(6), EMOTIONS, fontsize=7)
        ax.set_xlabel("Predicted"); ax.set_title(f"{display[n]} (macro-F1 {res[n]['macro_f1']:.3f})"); ax.grid(False)
    np.atleast_1d(axes)[0].set_ylabel("True")
    save(fig, "confusion_matrices.png")

    # ---- training curves (seed 0, mean +- range over folds)
    fig, axes = plt.subplots(2, len(names), figsize=(3.6 * len(names), 4.6), sharex="col")
    for j, n in enumerate(names):
        h = pd.read_csv(path("results", "experiment_logs", f"{n}_history.csv"))
        h = h[h.seed == h.seed.min()]
        for k, (metric, lab) in enumerate([("loss", "Cross-entropy loss"), ("f1", "Macro-F1")]):
            ax = axes[k, j]
            for split, col in [("train", SERIES[0]), ("val", SERIES[1])]:
                g = h.groupby("epoch")[f"{split}_{metric}"]
                ax.plot(g.mean().index, g.mean().values, color=col, label=split)
                ax.fill_between(g.mean().index, g.min().values, g.max().values, color=col, alpha=0.15, linewidth=0)
            ax.set_ylabel(lab) if j == 0 else None
            if k == 0:
                ax.set_title(display[n])
            if k == 1:
                ax.set_xlabel("Epoch")
        axes[0, j].legend(fontsize=7)
    save(fig, "training_curves.png")

    # ---- per-class F1 comparison
    fig, ax = plt.subplots(figsize=(7, 2.8))
    w = 0.8 / len(names)
    for k, n in enumerate(names):
        vals = [res[n]["per_class"][e]["f1"] for e in EMOTIONS]
        ax.bar(np.arange(6) + (k - (len(names) - 1) / 2) * w, vals, width=w * 0.92, color=MODEL_COLORS[display[n]],
               label=display[n])
    ax.set_xticks(range(6), [EMOTION_NAMES[e] for e in EMOTIONS]); ax.set_ylabel("F1 (mean of 3 seeds)")
    ax.set_ylim(0, 1); ax.legend(ncol=3, fontsize=7, loc="upper left")
    save(fig, "per_class_f1.png")

    # ---- overall comparison incl. ablations (dot + seed sd)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    order = tab.sort_values("macro_f1").variant.tolist()
    for i, n in enumerate(order):
        r = tab[tab.variant == n].iloc[0]
        main_flag = n in main
        col = MODEL_COLORS[display[n]] if main_flag else ("#9c9c9c")
        ax.errorbar(r.macro_f1, i, xerr=r.macro_f1_sd if r.seeds > 1 else None, fmt="o", color=col, markersize=7,
                    capsize=3)
        ax.text(r.macro_f1 + 0.008, i, f"{r.macro_f1:.3f}", va="center", fontsize=7, color=TEXT2)
    ax.set_yticks(range(len(order)), [display.get(n, n) + ("" if n in main else " (abl.)") for n in order], fontsize=7)
    ax.set_xlabel("Out-of-fold macro-F1 (5 speaker folds; error bar = SD over 3 seeds)")
    save(fig, "model_and_ablation_comparison.png")
    return res


def consolidate(ctx):
    """Write results/summary.json (everything the report and notebook quote) + experiment registry."""
    out = {}
    for f in ["eda", "model_metrics", "error_analysis", "fairness_baseline", "explainability", "mitigation",
              "robustness"]:
        p = path("results", "metrics", f"{f}.json")
        if p.exists():
            out[f] = load_json(p)
    out["split_report"] = load_json(path(ctx.cfg["data"]["processed_dir"], "split_report.json"))
    save_json(out, path("results", "summary.json"))
    from src.evaluation.registry import write_registry
    write_registry(ctx, out)
