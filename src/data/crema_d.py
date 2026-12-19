"""CREMA-D acquisition, validation, manifest construction and speaker-independent splitting.

CREMA-D (Cao et al., 2014): 7,442 clips from 91 actors, 12 sentences, 6 emotions.
File names follow  <ActorID>_<Sentence>_<Emotion>_<Level>.wav
Demographics (age, sex, race, ethnicity) come from the official VideoDemographics.csv and
crowd-sourced perceptual ratings from processedResults/summaryTable.csv. Nothing is inferred
from audio.
"""
from __future__ import annotations

import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from src.utils.common import EMOTIONS, VOTE_TO_EMO, get_logger, path, save_json

log = get_logger("data")

META_FILES = {
    "VideoDemographics.csv": "VideoDemographics.csv",
    "SentenceFilenames.csv": "SentenceFilenames.csv",
    "summaryTable.csv": "processedResults/summaryTable.csv",
    "tabulatedVotes.csv": "processedResults/tabulatedVotes.csv",
    "LICENSE.txt": "LICENSE.txt",
}
SENTENCES = {
    "IEO": "It's eleven o'clock", "TIE": "That is exactly what happened",
    "IOM": "I'm on my way to the meeting", "IWW": "I wonder what this is about",
    "TAI": "The airplane is almost full", "MTI": "Maybe tomorrow it will be cold",
    "IWL": "I would like a new alarm clock", "ITH": "I think I have a doctor's appointment",
    "DFA": "Don't forget a jacket", "ITS": "I think I've seen this before",
    "TSI": "The surface is slick", "WSI": "We'll stop in a couple of minutes",
}
LEVELS = {"LO": "Low", "MD": "Medium", "HI": "High", "XX": "Unspecified"}


# --------------------------------------------------------------------------- acquisition
def _fetch(url: str, dest: Path) -> str | None:
    if dest.exists() and dest.stat().st_size > 0:
        return None
    try:
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:   # timeout: no silent hangs
            f.write(r.read())
        tmp.rename(dest)
        return None
    except Exception as e:  # pragma: no cover - network dependent
        return f"{dest.name}: {e}"


def ensure_dataset(cfg: dict, download: bool = True) -> Path:
    """Make sure metadata and all WAV files exist locally; download missing files if allowed."""
    raw = path(cfg["data"]["raw_dir"])
    audio = raw / cfg["data"]["audio_subdir"]
    audio.mkdir(parents=True, exist_ok=True)
    for local, remote in META_FILES.items():
        dest = raw / local
        if not dest.exists():
            if not download:
                raise FileNotFoundError(f"missing {dest}; run with download enabled")
            log.info("downloading metadata %s", remote)
            err = _fetch(f"{cfg['data']['meta_url']}/{remote}", dest)
            if err:
                raise RuntimeError(err)
    names = pd.read_csv(raw / "SentenceFilenames.csv")["Filename"].str.strip().tolist()
    missing = [n for n in names if not (audio / f"{n}.wav").exists()]
    if missing:
        if not download:
            raise FileNotFoundError(f"{len(missing)} WAV files missing in {audio}")
        log.info("downloading %d missing WAV files from the official CREMA-D repository", len(missing))
        base = cfg["data"]["base_url"] + "/AudioWAV"
        with ThreadPoolExecutor(16) as ex:
            errs = [e for e in ex.map(lambda n: _fetch(f"{base}/{n}.wav", audio / f"{n}.wav"), missing) if e]
        if errs:
            raise RuntimeError(f"{len(errs)} downloads failed, e.g. {errs[:3]}")
    log.info("dataset present: %d WAV files in %s", len(names), audio)
    return raw


# --------------------------------------------------------------------------- audio I/O
def load_audio(file: str | Path, cfg: dict, trim: bool = True) -> np.ndarray:
    """Load -> mono -> 16 kHz -> trim leading/trailing silence -> truncate -> peak-normalise.

    The same function is used for every model so preprocessing is identical everywhere.
    """
    import librosa
    y, sr = sf.read(str(file), dtype="float32", always_2d=True)
    y = y.mean(axis=1)                                    # channel handling: average to mono
    target = cfg["data"]["sample_rate"]
    if sr != target:                                      # sample-rate handling
        y = librosa.resample(y, orig_sr=sr, target_sr=target)
    if trim and len(y) > 0:                               # remove leading/trailing silence
        yt, _ = librosa.effects.trim(y, top_db=cfg["data"]["trim_top_db"])
        if len(yt) >= int(0.3 * target):                  # never trim a clip to nothing
            y = yt
    y = y[: int(cfg["data"]["max_seconds"] * target)]     # duration management
    peak = np.abs(y).max() if len(y) else 0.0
    if peak > 0:                                          # amplitude normalisation (peak = 0.95)
        y = 0.95 * y / peak
    return y.astype(np.float32)


# --------------------------------------------------------------------------- manifest
def _age_group(age: int, bins: list[int]) -> str:
    for lo, hi in zip(bins[:-1], bins[1:]):
        if lo <= age < hi:
            return f"{lo}-{hi - 1}" if hi < bins[-1] else f"{lo}+"
    return f"{bins[-1]}+"


def _probe(file: Path) -> dict:
    info = sf.info(str(file))
    y, _ = sf.read(str(file), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    rms = float(np.sqrt(np.mean(y ** 2))) if len(y) else 0.0
    # frame energies (25 ms) for a crude recording-quality proxy: speech-to-floor ratio in dB
    fl = 400
    n = len(y) // fl
    if n >= 4:
        e = np.sqrt(np.mean(y[: n * fl].reshape(n, fl) ** 2, axis=1)) + 1e-8
        snr_proxy = float(20 * np.log10(np.percentile(e, 95) / np.percentile(e, 10)))
    else:
        snr_proxy = float("nan")
    return {"sr": info.samplerate, "channels": info.channels, "duration": info.frames / info.samplerate,
            "rms_db": 20 * np.log10(rms + 1e-10), "peak": float(np.abs(y).max()) if len(y) else 0.0,
            "clip_frac": float(np.mean(np.abs(y) > 0.999)) if len(y) else 0.0, "snr_proxy_db": snr_proxy}


def build_manifest(cfg: dict) -> pd.DataFrame:
    """One row per clip with labels, demographics, perceptual ratings and audio statistics."""
    raw = path(cfg["data"]["raw_dir"])
    audio = raw / cfg["data"]["audio_subdir"]
    names = pd.read_csv(raw / "SentenceFilenames.csv")["Filename"].str.strip().tolist()
    demo = pd.read_csv(raw / "VideoDemographics.csv")
    # crowd ratings: tabulatedVotes rows with id // 100000 == 1 are the audio-only ratings
    tv = pd.read_csv(raw / "tabulatedVotes.csv")
    tv.columns = ["id"] + list(tv.columns[1:])
    votes = tv[tv.id // 100000 == 1].set_index("fileName")

    rows = []
    for n in names:
        actor, sent, emo, lvl = n.split("_")
        rows.append({"file": n, "path": str(Path(cfg["data"]["raw_dir"]) / cfg["data"]["audio_subdir"] / f"{n}.wav"),
                     "speaker": int(actor), "sentence": sent, "emotion": emo, "intensity": lvl})
    df = pd.DataFrame(rows)
    with ThreadPoolExecutor(8) as ex:
        probes = list(ex.map(_probe, [audio / f"{n}.wav" for n in df.file]))
    df = pd.concat([df, pd.DataFrame(probes)], axis=1)

    demo = demo.rename(columns={"ActorID": "speaker"})
    df = df.merge(demo, on="speaker", how="left")
    df["AgeGroup"] = df["Age"].apply(lambda a: _age_group(int(a), cfg["fairness"]["age_bins"]))

    letters = {v: k for k, v in VOTE_TO_EMO.items()}
    v = votes.reindex(df.file)
    # plurality vote of audio-only raters (ties kept, e.g. "ANG:DIS") and its share of raters
    df["voice_vote"] = v["emoVote"].astype(str).map(lambda s: ":".join(VOTE_TO_EMO.get(x, x) for x in s.split(":"))).to_numpy()
    df["voice_agree"] = v["agreement"].to_numpy()
    df["n_raters"] = v["numResponses"].to_numpy()
    # human recognition rate = share of audio-only raters choosing the intended emotion
    counts = v[[letters[e] for e in EMOTIONS]].to_numpy()
    df["human_correct"] = [counts[i, EMOTIONS.index(e)] / max(v["numResponses"].iloc[i], 1) for i, e in enumerate(df.emotion)]
    df["label"] = df.emotion.map({e: i for i, e in enumerate(EMOTIONS)})

    # validation: flag corrupt / unusable clips (rules are data-independent thresholds from config)
    bad_short = df.duration < cfg["data"]["min_seconds"]
    bad_silent = df.rms_db < cfg["data"]["min_rms_db"]
    bad_long = df.duration > 3 * df.duration.median() + 5        # e.g. clips containing several takes
    df["exclude_reason"] = ""
    df.loc[bad_short, "exclude_reason"] = "too_short"
    df.loc[bad_silent, "exclude_reason"] = df.loc[bad_silent, "exclude_reason"] + "|silent"
    df.loc[bad_long, "exclude_reason"] = df.loc[bad_long, "exclude_reason"] + "|multi_take_outlier"
    df["exclude_reason"] = df.exclude_reason.str.strip("|")
    return df


# --------------------------------------------------------------------------- splitting
def speaker_folds(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Assign each *speaker* to one of K test folds, stratified by speaker attributes.

    Within each fold the remaining speakers are split into train / validation (also stratified,
    also by speaker), so no speaker ever appears in two partitions of the same fold.
    Returns a speaker-level table: speaker, fold, and val_in_fold_k columns.
    """
    k = cfg["splits"]["n_folds"]
    rng = np.random.default_rng(cfg["splits"]["seed"])
    spk = df.groupby("speaker").first()[cfg["splits"]["stratify_by"]].reset_index()
    spk["stratum"] = spk[cfg["splits"]["stratify_by"]].astype(str).agg("|".join, axis=1)
    spk["fold"] = -1
    offset = 0
    for _, g in spk.groupby("stratum"):
        ids = g.index.to_numpy().copy()
        rng.shuffle(ids)
        for j, i in enumerate(ids):                  # round-robin keeps strata balanced over folds
            spk.loc[i, "fold"] = (j + offset) % k
        offset += len(ids)
    for f in range(k):
        rest = spk[spk.fold != f]
        val = []
        for _, g in rest.groupby("stratum"):
            ids = g.speaker.to_numpy().copy()
            rng.shuffle(ids)
            n_val = int(round(len(ids) * cfg["splits"]["val_fraction"]))
            val.extend(ids[:n_val])
        # guarantee a minimum validation size
        if len(val) < 8:
            extra = [s for s in rest.speaker if s not in val]
            rng.shuffle(extra)
            val.extend(extra[: 8 - len(val)])
        spk[f"val_f{f}"] = spk.speaker.isin(val)
    return spk.drop(columns=["stratum"])


def fold_indices(df: pd.DataFrame, spk: pd.DataFrame, fold: int) -> dict[str, np.ndarray]:
    test_s = set(spk.loc[spk.fold == fold, "speaker"])
    val_s = set(spk.loc[(spk.fold != fold) & spk[f"val_f{fold}"], "speaker"])
    train_s = set(spk.speaker) - test_s - val_s
    assert not (test_s & val_s) and not (test_s & train_s) and not (val_s & train_s), "speaker leakage"
    idx = {"train": np.where(df.speaker.isin(train_s))[0],
           "val": np.where(df.speaker.isin(val_s))[0],
           "test": np.where(df.speaker.isin(test_s))[0]}
    return idx


def prepare(cfg: dict, force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build (or load cached) manifest and speaker-fold table."""
    out = path(cfg["data"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    mf, sf_ = out / "manifest.csv", out / "speaker_folds.csv"
    if mf.exists() and sf_.exists() and not force:
        return pd.read_csv(mf, keep_default_na=False, na_values=[""]), pd.read_csv(sf_)
    df_all = build_manifest(cfg)
    df_all.to_csv(out / "manifest_all.csv", index=False)
    excluded = df_all[df_all.exclude_reason != ""]
    df = df_all[df_all.exclude_reason == ""].reset_index(drop=True)
    spk = speaker_folds(df, cfg)
    df["fold"] = df.speaker.map(spk.set_index("speaker").fold)
    df.to_csv(mf, index=False)
    spk.to_csv(sf_, index=False)
    report = {"n_clips_listed": len(df_all), "n_excluded": len(excluded),
              "excluded": excluded[["file", "duration", "rms_db", "exclude_reason"]].to_dict("records"),
              "n_clips_used": len(df), "n_speakers": int(df.speaker.nunique()),
              "folds": {int(f): {"speakers": int((spk.fold == f).sum()), "clips": int((df.fold == f).sum())}
                        for f in sorted(spk.fold.unique())}}
    for f in range(cfg["splits"]["n_folds"]):
        idx = fold_indices(df, spk, f)
        report["folds"][f].update({p: int(len(v)) for p, v in idx.items()})
        report["folds"][f]["val_speakers"] = int(df.iloc[idx["val"]].speaker.nunique())
        report["folds"][f]["train_speakers"] = int(df.iloc[idx["train"]].speaker.nunique())
    save_json(report, out / "split_report.json")
    log.info("manifest: %d clips used, %d excluded, %d speakers", len(df), len(excluded), df.speaker.nunique())
    return pd.read_csv(mf, keep_default_na=False, na_values=[""]), spk
