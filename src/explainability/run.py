"""Experiment 5: explainability analysis for the LSTM and the WavLM classifier."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from src.data.crema_d import load_audio
from src.explainability.xai import (GROUP_NAMES, Explainable, band_shap, integrated_gradients,
                                    kernel_shap_check, lstm_group_shap, time_occlusion)
from src.features.acoustic import FEATURE_GROUPS, FEATURE_SETS
from src.training.experiments import load_model, lstm_input
from src.utils.common import EMOTION_NAMES, EMOTIONS, get_device, get_logger, load_json, path, save_json
from src.utils.plotting import DIV_CMAP, MODEL_COLORS, SERIES, TEXT2, plt, save

log = get_logger("xai")
LSTM, TRANS = "lstm_full", "wavlm_weighted"


def _stratified(df: pd.DataFrame, n: int, seed: int = 0) -> list[str]:
    """n clips stratified by emotion x sex (equal number per cell), reproducible."""
    per = max(1, n // (6 * 2))
    out = []
    for _, g in df.groupby(["emotion", "Sex"]):
        out += g.sample(min(per, len(g)), random_state=seed).file.tolist()
    return out


def run_explainability(ctx):
    df, cfg, xc = ctx.df, ctx.cfg, ctx.cfg["explainability"]
    out_dir = path("results", "explainability"); out_dir.mkdir(parents=True, exist_ok=True)
    cached = path("results", "metrics", "explainability.json")
    needed = [out_dir / f for f in ["lstm_group_shap.csv", "band_shap_LSTM.csv", "band_shap_WavLM.csv", "temporal_agreement.csv"]]
    if cached.exists() and all(f.exists() for f in needed) and not ctx.force and \
            path("figures", "xai_individual_examples.png").exists():
        log.info("explainability results cached; redrawing summary figures only (use --force to recompute)")
        res = load_json(cached)
        gs = pd.read_csv(needed[0]).merge(df[["file", "Sex", "emotion"]], on="file")
        bands = {k: pd.read_csv(out_dir / f"band_shap_{k}.csv").merge(df[["file", "Sex", "emotion"]], on="file") for k in ["LSTM", "WavLM"]}
        _figures(res, gs, bands, [f"{lo}-{hi} Hz" for lo, hi in xc["bands_hz"]])
        return res
    feats = ctx.feats["full"]
    res = {}

    # ---------- 1. exact group SHAP (LSTM)
    gs_file = out_dir / "lstm_group_shap.csv"
    if gs_file.exists() and not ctx.force:
        gs = pd.read_csv(gs_file)
    else:
        gs = lstm_group_shap(LSTM, df, feats, _stratified(df, xc["n_shap_clips"]))
        gs.to_csv(gs_file, index=False)
    gs = gs.merge(df[["file", "Sex", "emotion"]], on="file")
    pcols = [f"phi_true::{g}" for g in GROUP_NAMES]
    res["group_shap"] = {
        "n_clips": len(gs),
        "mean_abs_phi_pred": {g: float(gs[f"phi_pred::{g}"].abs().mean()) for g in GROUP_NAMES},
        "mean_phi_true_by_emotion": {e: {g: float(gs[gs.emotion == e][f"phi_true::{g}"].mean()) for g in GROUP_NAMES} for e in EMOTIONS},
        "mean_abs_phi_pred_by_sex": {s: {g: float(gs[gs.Sex == s][f"phi_pred::{g}"].abs().mean()) for g in GROUP_NAMES} for s in ["Female", "Male"]},
        "mean_phi_true_correct": {g: float(gs[gs.y == gs.pred][f"phi_true::{g}"].mean()) for g in GROUP_NAMES},
        "mean_phi_true_wrong": {g: float(gs[gs.y != gs.pred][f"phi_true::{g}"].mean()) for g in GROUP_NAMES},
        "group_dims": {g: s.stop - s.start for g, s in FEATURE_GROUPS.items()},
    }
    res["kernel_shap_check"] = [kernel_shap_check(LSTM, df, feats, f) for f in gs.file.iloc[:3]]

    # ---------- 2. frequency-band SHAP for both models
    from src.features.embeddings import FrozenEncoder
    enc = FrozenEncoder(cfg["transformer"]["backbones"]["wavlm"], get_device(cfg["project"]["device"]))
    ex_l = Explainable(LSTM, "lstm", cfg)
    ex_t = Explainable(TRANS, "emb", cfg, encoder=enc)
    band_files = _stratified(df, xc["n_band_clips"], seed=1)
    bands = {}
    for key, ex in [("LSTM", ex_l), ("WavLM", ex_t)]:
        f = out_dir / f"band_shap_{key}.csv"
        if f.exists() and not ctx.force:
            bands[key] = pd.read_csv(f)
        else:
            bands[key] = band_shap(ex, df, band_files, cfg)
            bands[key].to_csv(f, index=False)
        bands[key] = bands[key].merge(df[["file", "Sex", "emotion"]], on="file")
    bnames = [f"{lo}-{hi} Hz" for lo, hi in xc["bands_hz"]]
    res["band_shap"] = {k: {"mean_phi_pred": {b: float(v[f"phi_pred::{b}"].mean()) for b in bnames},
                            "by_sex": {s: {b: float(v[v.Sex == s][f"phi_pred::{b}"].mean()) for b in bnames} for s in ["Female", "Male"]},
                            "accuracy_on_subset": float((v.y == v.pred).mean())}
                        for k, v in bands.items()}

    # ---------- 3. learned layer weights (descriptive)
    lw = {}
    for name in ["wavlm_weighted", "wav2vec2_weighted"]:
        W = []
        for p in sorted(path("checkpoints", name).glob("fold*_seed*.pt")):
            m, _ = load_model(p)
            W.append(m.layer_weights().detach().numpy())
        lw[name] = {"mean": np.mean(W, 0).tolist(), "sd": np.std(W, 0).tolist()}
    res["layer_weights"] = lw

    # ---------- 4. individual explanations: IG (LSTM) + occlusion (both) on 4 example clips
    mv = {}
    for name in [LSTM, TRANS]:
        p = ctx.preds(name)
        mv[name] = p[p.seed == 0].set_index("file")
    j = mv[LSTM][["y", "pred"]].join(mv[TRANS][["pred"]], rsuffix="_t")
    j = j.join(df.set_index("file")[["duration", "intensity", "Sex"]])
    j = j[(j.duration > 1.8) & (j.duration < 3.2)]
    picks = []
    rng = np.random.default_rng(3)
    for cond, desc in [((j.y == j.pred) & (j.y == j.pred_t) & (j.y == 0) & (j.intensity == "HI"), "both correct (anger, high intensity)"),
                       ((j.y == j.pred) & (j.y == j.pred_t) & (j.y == 5), "both correct (sad)"),
                       ((j.y != j.pred) & (j.y == j.pred_t), "LSTM wrong, WavLM correct"),
                       ((j.y != j.pred) & (j.y != j.pred_t), "both wrong")]:
        cand = j[cond].index.tolist()
        if cand:
            picks.append((cand[rng.integers(len(cand))], desc))
    examples = []
    fig, axes = plt.subplots(len(picks), 2, figsize=(11, 2.5 * len(picks)), gridspec_kw={"width_ratios": [3, 2], "hspace": 0.55})
    for r, (fname, desc) in enumerate(picks):
        i = int(np.where(df.file == fname)[0][0]); fold = int(df.fold.iloc[i])
        m, st = load_model(path("checkpoints", LSTM, f"fold{fold}_seed0.pt"))
        x = lstm_input(feats[i], st)
        with torch.no_grad():
            pl = torch.softmax(m(torch.from_numpy(x)[None], torch.tensor([len(x)])), -1)[0].numpy()
        tgt = int(pl.argmax())
        ig = integrated_gradients(m, x, tgt, xc["ig_steps"])
        G = np.stack([ig[:, s].sum(1) for s in FEATURE_GROUPS.values()])           # [7, T]
        y = load_audio(path(df.path.iloc[i]), cfg)
        c_l, d_l, _ = time_occlusion(ex_l, y, fold, cfg)
        c_t, d_t, pt = time_occlusion(ex_t, y, fold, cfg)
        vmax = np.abs(G).max() + 1e-9
        ax = axes[r, 0]
        ax.imshow(G, aspect="auto", cmap=DIV_CMAP, vmin=-vmax, vmax=vmax,
                  extent=[0, G.shape[1] / 100, len(GROUP_NAMES) - 0.5, -0.5])
        ax.set_yticks(range(len(GROUP_NAMES)), [g.split(" (")[0] for g in GROUP_NAMES], fontsize=6.5); ax.grid(False)
        ax.set_title(f"{fname} | true {EMOTION_NAMES[EMOTIONS[int(df.label.iloc[i])]]} | LSTM: {EMOTION_NAMES[EMOTIONS[tgt]]} "
                     f"({pl[tgt]:.2f}), WavLM: {EMOTION_NAMES[EMOTIONS[int(pt.argmax())]]} ({pt.max():.2f}) - {desc}", fontsize=7.5)
        ax2 = axes[r, 1]
        ax2.plot(np.arange(len(y)) / 16000, y / np.abs(y).max() * 0.25 * max(d_l.max(), d_t.max(), 0.05), color="#cccccc", linewidth=0.4)
        ax2.plot(c_l, d_l, color=MODEL_COLORS["LSTM"], label="LSTM", linewidth=1.5)
        ax2.plot(c_t, d_t, color=MODEL_COLORS["WavLM"], label="WavLM", linewidth=1.5)
        ax2.axhline(0, color=TEXT2, linewidth=0.6)
        ax2.set_ylabel("Prob. drop", fontsize=7); ax2.tick_params(labelsize=7)
        if r == 0:
            ax2.legend(fontsize=7); ax2.set_title("Time occlusion (200 ms window at noise floor)", fontsize=8)
        if r == len(picks) - 1:
            ax.set_xlabel("Time (s) - Integrated Gradients summed per feature group (red = supports prediction)", fontsize=7)
            ax2.set_xlabel("Time (s)", fontsize=7)
        rho = spearmanr(d_l, d_t)[0] if len(d_l) > 2 else np.nan
        examples.append({"file": fname, "description": desc, "true": EMOTIONS[int(df.label.iloc[i])],
                         "lstm_pred": EMOTIONS[tgt], "lstm_conf": float(pl[tgt]), "wavlm_pred": EMOTIONS[int(pt.argmax())],
                         "wavlm_conf": float(pt.max()), "occlusion_spearman": float(rho),
                         "ig_group_totals": {g: float(G[k].sum()) for k, g in enumerate(GROUP_NAMES)}})
    save(fig, "xai_individual_examples.png")
    res["examples"] = examples

    # ---------- 5. temporal agreement between models on a sample of clips
    agree = []
    for fname in _stratified(df, 60, seed=5):
        i = int(np.where(df.file == fname)[0][0]); fold = int(df.fold.iloc[i])
        y = load_audio(path(df.path.iloc[i]), cfg)
        _, d_l, pl = time_occlusion(ex_l, y, fold, cfg)
        _, d_t, pt = time_occlusion(ex_t, y, fold, cfg)
        if len(d_l) > 3:
            agree.append({"file": fname, "rho": float(spearmanr(d_l, d_t)[0]),
                          "same_pred": bool(pl.argmax() == pt.argmax()),
                          "peak_rel_pos_lstm": float(np.argmax(d_l) / len(d_l)), "peak_rel_pos_wavlm": float(np.argmax(d_t) / len(d_t)),
                          "max_drop_lstm": float(d_l.max()), "max_drop_wavlm": float(d_t.max()),
                          "frac_windows_drop_gt_0.1_lstm": float(np.mean(d_l > 0.1)), "frac_windows_drop_gt_0.1_wavlm": float(np.mean(d_t > 0.1))})
    ag = pd.DataFrame(agree)
    ag.to_csv(out_dir / "temporal_agreement.csv", index=False)
    res["temporal_agreement"] = {"n": len(ag), "median_rho": float(ag.rho.median()), "mean_rho": float(ag.rho.mean()),
                                 "median_rho_same_pred": float(ag[ag.same_pred].rho.median()),
                                 "median_rho_diff_pred": float(ag[~ag.same_pred].rho.median()) if (~ag.same_pred).any() else None,
                                 "n_same_pred": int(ag.same_pred.sum()),
                                 "median_max_drop_lstm": float(ag.max_drop_lstm.median()), "median_max_drop_wavlm": float(ag.max_drop_wavlm.median()),
                                 "share_clips_single_window_flip_lstm": float((ag.max_drop_lstm > 0.5).mean()),
                                 "share_clips_single_window_flip_wavlm": float((ag.max_drop_wavlm > 0.5).mean()),
                                 "median_frac_windows_drop_gt_0.1_lstm": float(ag["frac_windows_drop_gt_0.1_lstm"].median()),
                                 "median_frac_windows_drop_gt_0.1_wavlm": float(ag["frac_windows_drop_gt_0.1_wavlm"].median())}
    save_json(res, path("results", "metrics", "explainability.json"))
    _figures(res, gs, bands, bnames)
    return res


def _figures(res, gs, bands, bnames):
    short = ["MFCC 1-13", "MFCC 14-40", "Δ MFCC", "ΔΔ MFCC", "Pitch", "Energy", "Spectral\nshape"]
    # global importance + by emotion heatmap
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.2), gridspec_kw={"width_ratios": [2, 3]})
    v = [res["group_shap"]["mean_abs_phi_pred"][g] for g in GROUP_NAMES]
    vf = [res["group_shap"]["mean_abs_phi_pred_by_sex"]["Female"][g] for g in GROUP_NAMES]
    vm = [res["group_shap"]["mean_abs_phi_pred_by_sex"]["Male"][g] for g in GROUP_NAMES]
    y = np.arange(len(GROUP_NAMES))
    ax[0].barh(y - 0.2, vf, height=0.38, color=SERIES[0], label="Female speakers")
    ax[0].barh(y + 0.2, vm, height=0.38, color=SERIES[1], label="Male speakers")
    ax[0].set_yticks(y, [g.replace("\n", " ") for g in short], fontsize=7); ax[0].invert_yaxis()
    ax[0].set_xlabel("Mean |Shapley value| (prob. of predicted class)"); ax[0].legend(fontsize=7)
    ax[0].set_title("(a) Global feature-group importance (LSTM)", fontsize=9)
    H = np.array([[res["group_shap"]["mean_phi_true_by_emotion"][e][g] for g in GROUP_NAMES] for e in EMOTIONS])
    vmax = np.abs(H).max()
    im = ax[1].imshow(H, cmap=DIV_CMAP, vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            ax[1].text(j, i, f"{H[i, j]:+.2f}", ha="center", va="center", fontsize=6.5)
    ax[1].set_xticks(range(len(GROUP_NAMES)), short, fontsize=6.5, rotation=0)
    ax[1].set_yticks(range(6), [EMOTION_NAMES[e] for e in EMOTIONS], fontsize=7); ax[1].grid(False)
    ax[1].set_title("(b) Mean Shapley value for the TRUE class, by emotion", fontsize=9)
    fig.colorbar(im, ax=ax[1], fraction=0.03)
    save(fig, "xai_lstm_group_shap.png")
    # band shap both models + by sex
    fig, ax = plt.subplots(1, 2, figsize=(10, 2.9), sharey=True)
    x = np.arange(len(bnames))
    for k, (key, v) in enumerate(bands.items()):
        ax[0].bar(x + (k - 0.5) * 0.38, [res["band_shap"][key]["mean_phi_pred"][b] for b in bnames], width=0.38,
                  color=MODEL_COLORS[key], label=key)
    blab = [b.replace(" Hz", "").replace("000", "k").replace("-", "–") + "\nHz" for b in bnames]
    ax[0].set_xticks(x, blab, fontsize=7); ax[0].legend(fontsize=7)
    ax[0].set_ylabel("Mean Shapley value"); ax[0].set_title("(a) Frequency-band contribution to predicted class", fontsize=9)
    for k, key in enumerate(bands):
        for s, ls in [("Female", "-"), ("Male", "--")]:
            ax[1].plot(x, [res["band_shap"][key]["by_sex"][s][b] for b in bnames], ls, color=MODEL_COLORS[key],
                       marker="o", markersize=4, label=f"{key}, {s}")
    ax[1].set_xticks(x, blab, fontsize=7); ax[1].legend(fontsize=6.5, ncol=2)
    ax[1].set_title("(b) Same, split by speaker sex", fontsize=9)
    save(fig, "xai_band_shap.png")
    # layer weights
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    for k, (name, lab) in enumerate([("wavlm_weighted", "WavLM"), ("wav2vec2_weighted", "wav2vec2")]):
        m = np.array(res["layer_weights"][name]["mean"]); s = np.array(res["layer_weights"][name]["sd"])
        xs = np.arange(len(m))
        ax.plot(xs, m, marker="o", markersize=4, color=MODEL_COLORS[lab], label=lab)
        ax.fill_between(xs, m - s, m + s, color=MODEL_COLORS[lab], alpha=0.15, linewidth=0)
    ax.axhline(1 / 13, color=TEXT2, linestyle=":", linewidth=1); ax.text(12, 1 / 13 + 0.003, "uniform", fontsize=7, color=TEXT2, ha="right")
    ax.set_xticks(range(13), ["CNN"] + [str(i) for i in range(1, 13)], fontsize=7)
    ax.set_xlabel("Encoder layer"); ax.set_ylabel("Learned softmax weight"); ax.legend(fontsize=7)
    save(fig, "xai_layer_weights.png")
