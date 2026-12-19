"""Frame-level acoustic features for the LSTM (Model A).

Per 25 ms frame (10 ms hop):
  * 40 MFCCs                     spectral envelope / vocal-tract shape
  * 40 delta MFCCs               first-order dynamics
  * 40 delta-delta MFCCs         second-order dynamics
  * log-F0 (YIN, 0 if unvoiced)  pitch / intonation
  * voicing flag                 voiced vs unvoiced frame
  * log RMS energy               loudness
  * zero-crossing rate           noisiness / fricatives
  * spectral centroid (kHz)      brightness
  * spectral roll-off (kHz)      high-frequency energy
  * spectral flatness            tonal vs noise-like
= 127 dimensions.  64 log-mel bands are also cached for the representation ablation.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.data.crema_d import load_audio
from src.utils.common import get_logger, path

log = get_logger("features")

FEATURE_GROUPS = {               # name -> column slice in the 127-d "full" vector
    "MFCC 1-13 (envelope)": slice(0, 13),
    "MFCC 14-40 (fine spectral)": slice(13, 40),
    "Delta MFCC": slice(40, 80),
    "Delta-delta MFCC": slice(80, 120),
    "Pitch (log-F0 + voicing)": slice(120, 122),
    "Energy (log-RMS)": slice(122, 123),
    "Spectral shape (ZCR, centroid, roll-off, flatness)": slice(123, 127),
}
FULL_DIM = 127
FEATURE_SETS = {                 # representation ablation: column selections of the cache
    "mfcc": list(range(0, 40)),
    "mfcc_delta": list(range(0, 120)),
    "full": list(range(0, FULL_DIM)),
}


def _names() -> list[str]:
    n = [f"mfcc{i+1}" for i in range(40)] + [f"d_mfcc{i+1}" for i in range(40)] + \
        [f"dd_mfcc{i+1}" for i in range(40)]
    return n + ["log_f0", "voiced", "log_rms", "zcr", "centroid_khz", "rolloff_khz", "flatness"]


FEATURE_NAMES = _names()


def extract_from_wave(y: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (full features [T,127], log-mel [T,64]) for a preprocessed waveform."""
    import librosa
    fc = cfg["features"]
    sr = cfg["data"]["sample_rate"]
    kw = dict(n_fft=fc["n_fft"], hop_length=fc["hop_length"])
    S = np.abs(librosa.stft(y, **kw)) ** 2
    mel = librosa.feature.melspectrogram(S=S, sr=sr, n_mels=fc["n_mels"])
    logmel = librosa.power_to_db(mel + 1e-10)
    mel40 = librosa.feature.melspectrogram(S=S, sr=sr, n_mels=64)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel40 + 1e-10), n_mfcc=fc["n_mfcc"])
    width = 9 if mfcc.shape[1] >= 9 else (mfcc.shape[1] // 2) * 2 + 1
    if width >= 3:
        d1 = librosa.feature.delta(mfcc, width=width, order=1)
        d2 = librosa.feature.delta(mfcc, width=width, order=2)
    else:
        d1 = np.zeros_like(mfcc)
        d2 = np.zeros_like(mfcc)
    T = mfcc.shape[1]
    f0 = librosa.yin(y, fmin=fc["fmin_f0"], fmax=fc["fmax_f0"], sr=sr, frame_length=1024, hop_length=fc["hop_length"])
    f0 = _fit(f0, T)
    rms = _fit(librosa.feature.rms(S=np.sqrt(S), frame_length=fc["n_fft"])[0], T)
    voiced = (rms > 0.1 * rms.max()) & (f0 < fc["fmax_f0"] * 0.98) & (f0 > fc["fmin_f0"] * 1.02)
    log_f0 = np.where(voiced, np.log(f0), 0.0)
    zcr = _fit(librosa.feature.zero_crossing_rate(y, frame_length=fc["n_fft"], hop_length=fc["hop_length"])[0], T)
    cent = _fit(librosa.feature.spectral_centroid(S=np.sqrt(S), sr=sr)[0], T) / 1000.0
    roll = _fit(librosa.feature.spectral_rolloff(S=np.sqrt(S), sr=sr)[0], T) / 1000.0
    flat = _fit(librosa.feature.spectral_flatness(S=np.sqrt(S))[0], T)
    full = np.vstack([mfcc, d1, d2, log_f0, voiced.astype(float), np.log(rms + 1e-6), zcr, cent, roll, flat]).T
    return full.astype(np.float32), logmel.T.astype(np.float32)


def _fit(v: np.ndarray, T: int) -> np.ndarray:
    if len(v) >= T:
        return v[:T]
    return np.pad(v, (0, T - len(v)), mode="edge")


def _extract_one(args):
    p, cfg = args
    y = load_audio(path(p), cfg)
    return extract_from_wave(y, cfg)


def extract_all(df: pd.DataFrame, cfg: dict, force: bool = False, tag: str = "") -> dict:
    """Extract and cache features for every clip in the manifest (variable length, ragged)."""
    out = path(cfg["data"]["processed_dir"], f"acoustic_features{tag}.npz")
    if out.exists() and not force:
        z = np.load(out, allow_pickle=True)
        if list(z["files"]) == df.file.tolist():
            return {"full": list(z["full"]), "logmel": list(z["logmel"]), "files": list(z["files"])}
        log.info("feature cache does not match manifest; re-extracting")
    log.info("extracting acoustic features for %d clips", len(df))
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(_extract_one, [(p, cfg) for p in df.path], chunksize=32))
    full = np.empty(len(res), dtype=object)
    logmel = np.empty(len(res), dtype=object)
    for i, (a, b) in enumerate(res):
        full[i], logmel[i] = a, b
    np.savez(out, full=full, logmel=logmel, files=np.array(df.file.tolist()))
    return {"full": list(full), "logmel": list(logmel), "files": df.file.tolist()}
