"""Experiment 7 (recording conditions): CREMA-D was recorded in one studio, so recording condition
is simulated by adding white Gaussian noise at fixed SNRs to every clip. Out-of-fold models (seed 0)
are evaluated on the noisy versions of their own test speakers, overall and per group."""
from __future__ import annotations

import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from src.data.crema_d import fold_indices, load_audio
from src.features.acoustic import FEATURE_SETS, extract_from_wave
from src.fairness.groupwise import group_analysis
from src.training.experiments import load_model, lstm_input
from src.utils.common import EMOTIONS, get_logger, path, save_json
from src.utils.plotting import MODEL_COLORS, SERIES, plt, save

log = get_logger("robustness")


def add_noise(y: np.ndarray, snr_db: float, key: str) -> np.ndarray:
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    p = np.mean(y ** 2)
    n = rng.standard_normal(len(y)).astype(np.float32) * np.sqrt(p / 10 ** (snr_db / 10))
    return (y + n).astype(np.float32)


def _noisy_feat(args):
    p, cfg, snr, key = args
    return extract_from_wave(add_noise(load_audio(path(p), cfg), snr, key), cfg)[0]


def _predict_lstm(df, spk, feats, name="lstm_full"):
    rows = []
    for f in sorted(df.fold.unique()):
        m, st = load_model(path("checkpoints", name, f"fold{f}_seed0.pt"))
        idx = fold_indices(df, spk, f)["test"]
        for b in range(0, len(idx), 128):
            ids = idx[b: b + 128]
            xs = [lstm_input(feats[i], st) for i in ids]
            T = max(len(x) for x in xs)
            X = torch.zeros(len(xs), T, xs[0].shape[1])
            for k, x in enumerate(xs):
                X[k, : len(x)] = torch.from_numpy(x)
            with torch.no_grad():
                P = torch.softmax(m(X, torch.tensor([len(x) for x in xs])), -1).numpy()
            rows += [{"file": df.file.iloc[i], "seed": 0, "fold": f, "y": int(df.label.iloc[i]), "pred": int(P[k].argmax())}
                     for k, i in enumerate(ids)]
    return pd.DataFrame(rows)


def _predict_emb(df, spk, E, name="wavlm_weighted"):
    rows = []
    for f in sorted(df.fold.unique()):
        m, _ = load_model(path("checkpoints", name, f"fold{f}_seed0.pt"))
        idx = fold_indices(df, spk, f)["test"]
        with torch.no_grad():
            P = torch.softmax(m(torch.from_numpy(E[idx])), -1).numpy()
        rows += [{"file": df.file.iloc[i], "seed": 0, "fold": f, "y": int(df.label.iloc[i]), "pred": int(P[k].argmax())}
                 for k, i in enumerate(idx)]
    return pd.DataFrame(rows)


def run_robustness(ctx, snrs=(20, 10, 5)):
    from src.features.embeddings import extract_embeddings
    df, cfg, spk = ctx.df, ctx.cfg, ctx.spk
    out = {"snr_db": list(snrs), "models": {"LSTM": {}, "WavLM": {}}}
    conds = {"clean": None, **{f"{s}dB": s for s in snrs}}
    for cname, snr in conds.items():
        pfile = path("results", "predictions", f"robust_{cname}.csv")
        if pfile.exists() and not ctx.force:
            allp = pd.read_csv(pfile)
        else:
            if snr is None:
                fl, E = ctx.feats["full"], ctx.emb("wavlm")
            else:
                cache = path(cfg["data"]["processed_dir"], f"acoustic_noisy_{cname}.npy")
                if cache.exists():
                    fl = list(np.load(cache, allow_pickle=True))
                else:
                    log.info("extracting noisy (%s) acoustic features", cname)
                    with ProcessPoolExecutor(8) as ex:
                        fl = list(ex.map(_noisy_feat, [(p, cfg, snr, f) for p, f in zip(df.path, df.file)], chunksize=32))
                    arr = np.empty(len(fl), dtype=object); arr[:] = fl
                    np.save(cache, arr, allow_pickle=True)
                E = extract_embeddings(df, cfg, "wavlm", tag=f"_noisy_{cname}",
                                       waves_fn=lambda i, s=snr: add_noise(load_audio(path(df.path.iloc[i]), cfg), s, df.file.iloc[i]))
            pl, pt = _predict_lstm(df, spk, fl), _predict_emb(df, spk, E)
            allp = pd.concat([pl.assign(model="LSTM"), pt.assign(model="WavLM")])
            allp.to_csv(pfile, index=False)
        for mname, g in allp.groupby("model"):
            ga = group_analysis(g, df, "Sex", n_boot=500, n_perm=500)
            accs = {x["group"]: x["accuracy"] for x in ga["groups"]}
            from sklearn.metrics import f1_score
            out["models"][mname][cname] = {"accuracy": float((g.pred == g.y).mean()),
                                           "macro_f1": float(f1_score(g.y, g.pred, average="macro")),
                                           "sex_acc": accs, "sex_gap": ga["disparity"]["acc_gap"]["value"],
                                           "sex_gap_p": ga["disparity"]["acc_gap"]["p_perm"],
                                           "pred_distribution": {e: float(np.mean(g.pred == k)) for k, e in enumerate(EMOTIONS)}}
            ga2 = group_analysis(g, df, "AgeGroup", n_boot=300, n_perm=300)
            out["models"][mname][cname]["age_gap"] = ga2["disparity"]["acc_gap"]["value"]
            out["models"][mname][cname]["age_acc"] = {x["group"]: x["accuracy"] for x in ga2["groups"]}
    save_json(out, path("results", "metrics", "robustness.json"))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.0), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    xs = list(conds)
    for mname in ["LSTM", "WavLM"]:
        r = out["models"][mname]
        ax[0].plot(xs, [r[c]["macro_f1"] for c in xs], marker="o", color=MODEL_COLORS[mname], label=mname)
        for s_, ls in [("Female", "-"), ("Male", "--")]:
            ax[1].plot(xs, [r[c]["sex_acc"][s_] for c in xs], ls, marker="o", markersize=4, color=MODEL_COLORS[mname],
                       label=f"{mname}, {s_}")
    ax[0].axhline(1 / 6, color="#9c9c9c", linestyle=":", linewidth=1); ax[0].text(3, 1 / 6 + 0.01, "chance", fontsize=7, color="#666666", ha="right")
    ax[0].set_ylabel("Macro-F1"); ax[0].set_title("(a) Overall, white noise at decreasing SNR", fontsize=9); ax[0].legend(fontsize=7)
    ax[1].set_ylabel("Accuracy"); ax[1].set_title("(b) By speaker sex", fontsize=9); ax[1].legend(fontsize=6.5, ncol=2)
    # (c) where do predictions go? share of predicted classes, clean vs 20 dB
    bars = [(m, c) for m in ["LSTM", "WavLM"] for c in ["clean", "20dB"]]
    bottom = np.zeros(len(bars))
    for k, e in enumerate(EMOTIONS):
        vals = np.array([out["models"][m][c]["pred_distribution"][e] for m, c in bars])
        ax[2].bar(range(len(bars)), vals, bottom=bottom, color=SERIES[k], label=e, edgecolor="white", linewidth=1, width=0.65)
        bottom += vals
    ax[2].set_xticks(range(len(bars)), [f"{m}\n{c}" for m, c in bars], fontsize=7)
    ax[2].set_ylabel("Share of predictions"); ax[2].set_title("(c) Predicted classes collapse under noise", fontsize=9)
    ax[2].legend(fontsize=6.5, ncol=1, bbox_to_anchor=(1.0, 1.0), loc="upper left")
    save(fig, "robustness_noise.png")
    return out
