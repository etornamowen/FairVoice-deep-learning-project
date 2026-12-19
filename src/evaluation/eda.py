"""Exploratory data analysis: figures in figures/eda_*.png and numbers in results/metrics/eda.json."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.crema_d import load_audio
from src.utils.common import EMOTION_NAMES, EMOTIONS, load_json, path, save_json
from src.utils.plotting import SERIES, TEXT2, plt, save


def run_eda(df: pd.DataFrame, cfg: dict, feats: dict | None = None) -> dict:
    spk = df.groupby("speaker").first()
    out = {
        "n_clips": len(df), "n_speakers": int(df.speaker.nunique()),
        "emotion_counts": df.emotion.value_counts().reindex(EMOTIONS).to_dict(),
        "intensity_counts": df.intensity.value_counts().to_dict(),
        "sentence_counts": df.sentence.value_counts().to_dict(),
        "speakers_by": {a: spk[a].value_counts().to_dict() for a in ["Sex", "AgeGroup", "Race", "Ethnicity"]},
        "clips_by": {a: df[a].value_counts().to_dict() for a in ["Sex", "AgeGroup", "Race", "Ethnicity"]},
        "age": {"min": int(spk.Age.min()), "max": int(spk.Age.max()), "mean": float(spk.Age.mean()),
                "median": float(spk.Age.median())},
        "duration": {k: float(v) for k, v in df.duration.describe().items()},
        "clips_per_speaker": {k: float(v) for k, v in df.groupby("speaker").size().describe().items()},
        "human_audio_accuracy": float(df.human_correct.mean()),
        "human_audio_accuracy_by_emotion": df.groupby("emotion").human_correct.mean().reindex(EMOTIONS).to_dict(),
        "human_audio_accuracy_by_sex": df.groupby("Sex").human_correct.mean().to_dict(),
        "human_audio_accuracy_by_race": df.groupby("Race").human_correct.mean().to_dict(),
        "snr_proxy_db": {k: float(v) for k, v in df.snr_proxy_db.describe().items()},
        "clipping_clips": int((df.clip_frac > 0.001).sum()),
        "imbalance_ratio": float(df.emotion.value_counts().max() / df.emotion.value_counts().min()),
        "race_by_sex": pd.crosstab(spk.Race, spk.Sex).to_dict(),
    }
    # ---- Figure: class distribution + intensity
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 2.9))
    c = df.emotion.value_counts().reindex(EMOTIONS)
    ax[0].bar([EMOTION_NAMES[e] for e in EMOTIONS], c.values, color=SERIES[0], width=0.65)
    for i, v in enumerate(c.values):
        ax[0].text(i, v + 15, str(v), ha="center", fontsize=8, color=TEXT2)
    ax[0].set_title("(a) Clips per emotion"); ax[0].set_ylabel("Clips")
    ct = pd.crosstab(df.emotion, df.intensity).reindex(EMOTIONS)[["XX", "LO", "MD", "HI"]]
    bottom = np.zeros(len(EMOTIONS))
    for k, col in enumerate(ct.columns):
        ax[1].bar([EMOTION_NAMES[e] for e in EMOTIONS], ct[col].values, bottom=bottom, color=SERIES[k],
                  width=0.65, label={"XX": "Unspecified", "LO": "Low", "MD": "Medium", "HI": "High"}[col],
                  edgecolor="white", linewidth=1)
        bottom += ct[col].values
    ax[1].set_title("(b) Intensity label per emotion"); ax[1].legend(fontsize=7, ncol=2, loc="lower right")
    save(fig, "eda_emotion_distribution.png")

    # ---- Figure: speakers (demographics)
    fig, ax = plt.subplots(1, 4, figsize=(10.5, 2.8), gridspec_kw={"width_ratios": [2, 4, 4.4, 2]})
    for a, (attr, title) in zip(ax, [("Sex", "Sex"), ("AgeGroup", "Age group"), ("Race", "Race"),
                                     ("Ethnicity", "Ethnicity")]):
        vc = spk[attr].value_counts().sort_index()
        a.bar(range(len(vc)), vc.values, color=SERIES[0], width=0.65)
        a.set_xticks(range(len(vc)), [str(x).replace("African American", "African\nAmerican").replace("Not Hispanic", "Not\nHispanic").replace("Caucasian", "Cauca-\nsian") for x in vc.index], fontsize=7)
        for i, v in enumerate(vc.values):
            a.text(i, v + 0.6, str(v), ha="center", fontsize=7, color=TEXT2)
        a.set_title(f"{title} (speakers)")
    ax[0].set_ylabel("Speakers")
    save(fig, "eda_demographics.png")

    # ---- Figure: per-speaker clips + age histogram by sex + durations
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.7))
    cps = df.groupby("speaker").size()
    ax[0].bar(range(len(cps)), cps.sort_values().values, color=SERIES[0], width=0.9)
    ax[0].set_title("(a) Clips per speaker (sorted)"); ax[0].set_xlabel("Speaker rank"); ax[0].set_ylabel("Clips")
    for k, s in enumerate(["Female", "Male"]):
        ax[1].hist(spk[spk.Sex == s].Age, bins=range(20, 76, 5), alpha=0.75, color=SERIES[k], label=s,
                   edgecolor="white")
    ax[1].legend(fontsize=7); ax[1].set_title("(b) Speaker age by sex"); ax[1].set_xlabel("Age (years)")
    for k, e in enumerate(EMOTIONS):
        ax[2].hist(df[df.emotion == e].duration, bins=np.arange(1, 5.6, 0.15), histtype="step", color=SERIES[k],
                   label=EMOTION_NAMES[e], linewidth=1.4)
    ax[2].set_title("(c) Clip duration by emotion"); ax[2].set_xlabel("Seconds"); ax[2].legend(fontsize=6.5, ncol=2)
    save(fig, "eda_speakers_durations.png")

    # ---- Figure: signal examples (waveform + log-mel + F0) for one sentence, one speaker
    import librosa
    import librosa.display
    sub = df[(df.speaker == df.speaker.iloc[0]) & (df.sentence == "IEO")]
    sub = sub[sub.intensity.isin(["HI", "XX"])].drop_duplicates("emotion").set_index("emotion").reindex(EMOTIONS).dropna(subset=["file"])
    fig, axes = plt.subplots(2, len(sub), figsize=(11, 3.6), sharey="row")
    for j, (emo, r) in enumerate(sub.iterrows()):
        y = load_audio(path(r.path), cfg)
        t = np.arange(len(y)) / 16000
        axes[0, j].plot(t, y, color=SERIES[0], linewidth=0.5)
        axes[0, j].set_title(f"{EMOTION_NAMES[emo]}", fontsize=9); axes[0, j].set_xlim(0, t[-1])
        S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=16000, n_fft=400, hop_length=160, n_mels=64))
        librosa.display.specshow(S, sr=16000, hop_length=160, x_axis="time", y_axis="mel", ax=axes[1, j], cmap="magma")
        f0 = librosa.yin(y, fmin=60, fmax=500, sr=16000, frame_length=1024, hop_length=160)
        e = librosa.feature.rms(y=y, frame_length=400, hop_length=160)[0][: len(f0)]
        f0 = np.where(e[: len(f0)] > 0.1 * e.max(), f0[: len(e)], np.nan)        # voiced frames only
        axes[1, j].plot(np.arange(len(f0)) * 0.01, f0, color="white", linewidth=1.0)
        axes[1, j].set_xlabel("s"); axes[1, j].grid(False)
        if j:
            axes[1, j].set_ylabel("")
    axes[0, 0].set_ylabel("Amplitude")
    fig.suptitle(f"Speaker {int(sub.speaker.iloc[0])}, sentence \"It's eleven o'clock\": waveform (top), log-mel "
                 "spectrogram with YIN F0 contour in white (bottom)", fontsize=9)
    save(fig, "eda_signal_examples.png")

    # ---- Figure: prosodic statistics by emotion and by sex (from cached features)
    if feats is not None:
        f0m, rmsm = [], []
        for x in feats["full"]:
            v = x[:, 121] > 0.5
            f0m.append(np.exp(x[v, 120]).mean() if v.any() else np.nan)
            # clips are peak-normalised, so absolute loudness is removed by design; the within-clip
            # dynamic range of log-energy (P95 - P10) is the level-independent arousal cue
            rmsm.append(np.percentile(x[:, 122], 95) - np.percentile(x[:, 122], 10))
        d = df.assign(f0=f0m, logrms=rmsm)
        out["mean_f0_by_sex"] = d.groupby("Sex").f0.median().to_dict()
        out["mean_f0_by_emotion"] = d.groupby("emotion").f0.median().reindex(EMOTIONS).to_dict()
        out["energy_range_by_emotion"] = d.groupby("emotion").logrms.median().reindex(EMOTIONS).to_dict()
        fig, ax = plt.subplots(1, 2, figsize=(8.6, 2.8))
        w = 0.38
        for k, s in enumerate(["Female", "Male"]):
            med = d[d.Sex == s].groupby("emotion").f0.median().reindex(EMOTIONS)
            ax[0].bar(np.arange(6) + (k - 0.5) * w, med.values, width=w, color=SERIES[k], label=s)
            med = d[d.Sex == s].groupby("emotion").logrms.median().reindex(EMOTIONS)
            ax[1].bar(np.arange(6) + (k - 0.5) * w, med.values, width=w, color=SERIES[k], label=s)
        for a in ax:
            a.set_xticks(range(6), [EMOTION_NAMES[e] for e in EMOTIONS], fontsize=8)
        ax[0].set_title("(a) Median F0 of voiced frames (Hz)"); ax[0].legend(fontsize=7)
        ax[1].set_title("(b) Median energy dynamic range (P95 - P10 of log-RMS)")
        save(fig, "eda_prosody_by_emotion_sex.png")

    # ---- Figure: human (crowd) audio-only recognition per emotion
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    h = df.groupby("emotion").human_correct.mean().reindex(EMOTIONS)
    ax.bar([EMOTION_NAMES[e] for e in EMOTIONS], h.values, color=SERIES[0], width=0.65)
    ax.axhline(df.human_correct.mean(), color=TEXT2, linestyle="--", linewidth=1)
    ax.text(5.4, df.human_correct.mean() + 0.02, f"overall {df.human_correct.mean():.2f}", ha="right", fontsize=7, color=TEXT2)
    ax.set_ylim(0, 1); ax.set_title("Crowd-sourced audio-only recognition rate")
    save(fig, "eda_human_recognition.png")
    save_json(out, path("results", "metrics", "eda.json"))
    return out
