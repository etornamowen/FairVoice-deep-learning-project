"""Experiment 3 (error analysis): confusions, conditions that drive errors, and comparison with
crowd-sourced human listeners (CREMA-D audio-only ratings)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.evaluation.metrics import majority_vote
from src.fairness.groupwise import speaker_table
from src.utils.common import EMOTION_NAMES, EMOTIONS, path, save_json
from src.utils.plotting import MODEL_COLORS, SERIES, TEXT2, plt, save


def _acc_by(m: pd.DataFrame, col: str) -> dict:
    return {str(k): {"accuracy": float(g.correct.mean()), "n": int(len(g))} for k, g in m.groupby(col, observed=True)}


def run_error_analysis(ctx, main: dict, display: dict):
    df = ctx.df
    out = {}
    clip = {}
    for name in main:
        mv = majority_vote(ctx.preds(name)).merge(df, on="file", suffixes=("", "_m"))
        mv["correct"] = (mv.pred == mv.y).astype(float)
        mv["dur_q"] = pd.qcut(mv.duration, 4, labels=["Q1 (shortest)", "Q2", "Q3", "Q4 (longest)"])
        mv["snr_t"] = pd.qcut(mv.snr_proxy_db, 3, labels=["low", "mid", "high"])
        mv["agree_bin"] = pd.cut(mv.human_correct, [-0.01, 0.25, 0.5, 0.75, 1.01], labels=["0-25%", "25-50%", "50-75%", "75-100%"])
        clip[name] = mv
        cm = pd.crosstab(mv.y, mv.pred).reindex(index=range(6), columns=range(6), fill_value=0).to_numpy()
        off = [(EMOTIONS[i], EMOTIONS[j], int(cm[i, j])) for i in range(6) for j in range(6) if i != j]
        off.sort(key=lambda t: -t[2])
        n_err = int((mv.pred != mv.y).sum())
        wrong = mv[mv.correct == 0]
        r = {
            "n_errors": n_err,
            "top_confusions": [{"true": a, "pred": b, "count": c, "share_of_errors": c / n_err} for a, b, c in off[:8]],
            "by_intensity": _acc_by(mv, "intensity"), "by_sentence": _acc_by(mv, "sentence"),
            "by_duration_quartile": _acc_by(mv, "dur_q"), "by_snr_tertile": _acc_by(mv, "snr_t"),
            "by_human_agreement": _acc_by(mv, "agree_bin"),
            "acc_when_humans_right": float(mv[mv.human_correct >= 0.5].correct.mean()),
            "acc_when_humans_wrong": float(mv[mv.human_correct < 0.5].correct.mean()),
            "corr_conf_vs_human_rate": float(spearmanr(mv.conf, mv.human_correct)[0]),
            "errors_matching_crowd_vote": float(np.mean([EMOTIONS[p] in str(v).split(":") for p, v in zip(wrong.pred, wrong.voice_vote)])),
            "confidence_correct": float(mv[mv.correct == 1].conf.mean()),
            "confidence_wrong": float(wrong.conf.mean()),
        }
        st = speaker_table(ctx.preds(name), df)
        rho, p = spearmanr(st.accuracy, st.human_acc)
        r["speaker_acc"] = {"min": float(st.accuracy.min()), "max": float(st.accuracy.max()),
                            "median": float(st.accuracy.median()), "sd": float(st.accuracy.std()),
                            "spearman_vs_human": float(rho), "spearman_p": float(p),
                            "worst5": st.nsmallest(5, "accuracy")[["speaker", "Sex", "Age", "Race", "accuracy", "human_acc"]].to_dict("records")}
        st.to_csv(path("results", "tables", f"speaker_accuracy_{name}.csv"), index=False)
        hc = wrong.sort_values("conf", ascending=False).head(10)
        r["high_confidence_errors"] = hc[["file", "speaker", "Sex", "Race", "intensity", "conf", "voice_vote", "human_correct"]].assign(
            true=hc.y.map(lambda k: EMOTIONS[k]), pred=hc.pred.map(lambda k: EMOTIONS[k])).to_dict("records")
        out[name] = r
    # overlap between LSTM and best transformer errors
    a, b = clip["lstm_full"], clip["wavlm_weighted"]
    j = a[["file", "correct"]].merge(b[["file", "correct"]], on="file", suffixes=("_lstm", "_wavlm"))
    out["overlap_lstm_wavlm"] = {
        "both_correct": float(((j.correct_lstm == 1) & (j.correct_wavlm == 1)).mean()),
        "only_lstm_correct": float(((j.correct_lstm == 1) & (j.correct_wavlm == 0)).mean()),
        "only_wavlm_correct": float(((j.correct_lstm == 0) & (j.correct_wavlm == 1)).mean()),
        "both_wrong": float(((j.correct_lstm == 0) & (j.correct_wavlm == 0)).mean())}
    # human reference: crowd vote accuracy on the same clips
    out["human_reference"] = {"accuracy": float(df.human_correct.mean()),
                              "by_emotion": df.groupby("emotion").human_correct.mean().reindex(EMOTIONS).to_dict()}
    save_json(out, path("results", "metrics", "error_analysis.json"))

    # ---- figure: accuracy across conditions (intensity, human agreement, duration)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.9), sharey=True)
    for ax, (col, title, order) in zip(axes, [("intensity", "(a) Labelled intensity", ["LO", "MD", "HI", "XX"]),
                                               ("agree_bin", "(b) Share of human listeners correct", ["0-25%", "25-50%", "50-75%", "75-100%"]),
                                               ("dur_q", "(c) Clip-duration quartile", ["Q1 (shortest)", "Q2", "Q3", "Q4 (longest)"])]):
        w = 0.8 / len(main)
        for k, name in enumerate(main):
            accs = clip[name].groupby(col, observed=True).correct.mean().reindex(order)
            ax.bar(np.arange(len(order)) + (k - (len(main) - 1) / 2) * w, accs.values, width=w * 0.92, color=MODEL_COLORS[display[name]],
                   label=display[name])
        ax.set_xticks(range(len(order)), [o.replace(" (shortest)", "\nshortest").replace(" (longest)", "\nlongest") for o in order], fontsize=7)
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("Accuracy (seed-averaged)"); axes[0].legend(fontsize=7); axes[0].set_ylim(0, 1)
    save(fig, "error_conditions.png")

    # ---- figure: per-speaker model accuracy vs human accuracy
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.1))
    for k, name in enumerate(["lstm_full", "wavlm_weighted"]):
        st = pd.read_csv(path("results", "tables", f"speaker_accuracy_{name}.csv"))
        for s, mk in [("Female", "o"), ("Male", "s")]:
            q = st[st.Sex == s]
            ax[k].scatter(q.human_acc, q.accuracy, s=22, marker=mk, color=SERIES[0 if s == "Female" else 1],
                          edgecolor="white", linewidth=0.6, label=s)
        ax[k].set_title(f"{display[name]}: Spearman rho = {out[name]['speaker_acc']['spearman_vs_human']:.2f}", fontsize=9)
        ax[k].set_xlabel("Crowd (human) audio-only accuracy per speaker")
    ax[0].set_ylabel("Model accuracy per speaker"); ax[0].legend(fontsize=7)
    save(fig, "speaker_model_vs_human.png")
    return out
