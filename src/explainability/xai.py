"""Explainability for both models. Every explanation uses the *out-of-fold* model, i.e. the fold
model that never saw the explained speaker during training.

1. Exact group Shapley values (SHAP with exhaustive coalition enumeration) for the LSTM over 7
   acoustic feature groups. A feature group is "absent" when it is replaced by its training mean
   (0 after standardisation). With 7 groups all 2^7 = 128 coalitions are evaluated, so the values
   are exact rather than sampled; the implementation is cross-checked against shap.KernelExplainer.
2. Integrated Gradients (Sundararajan et al., 2017) over the LSTM input (time x feature).
3. Frequency-band Shapley values for BOTH models: the waveform is split into 5 bands in the FFT
   domain and a band is "absent" when its spectrum is zeroed; 2^5 = 32 coalitions per clip. This
   asks the same question of both architectures: which parts of the spectrum drive the decision?
4. Time-occlusion profiles for BOTH models (sliding silence window over the waveform).
5. Learned layer weights of the transformer head (descriptive only; not causal).
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import torch

from src.data.crema_d import load_audio
from src.features.acoustic import FEATURE_GROUPS, FEATURE_SETS, extract_from_wave
from src.training.experiments import load_model, lstm_input
from src.utils.common import EMOTIONS, get_logger, path

log = get_logger("xai")


# --------------------------------------------------------------------------- Shapley utilities
def coalitions(n: int) -> np.ndarray:
    return np.array(list(itertools.product([0, 1], repeat=n)), dtype=bool)   # [2^n, n]


def shapley_from_values(Z: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Exact Shapley values from coalition values.

    Z: [2^n, n] boolean coalitions, v: [2^n, ...] value of each coalition. Returns [n, ...].
    """
    n = Z.shape[1]
    index = {tuple(z): i for i, z in enumerate(Z)}
    phi = np.zeros((n,) + v.shape[1:])
    for i in range(n):
        for k, z in enumerate(Z):
            if z[i]:
                continue
            s = int(z.sum())
            wgt = math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n)
            z2 = z.copy(); z2[i] = True
            phi[i] += wgt * (v[index[tuple(z2)]] - v[k])
    return phi


# --------------------------------------------------------------------------- LSTM group SHAP
GROUP_NAMES = list(FEATURE_GROUPS)


@torch.no_grad()
def lstm_group_values(model, x_std: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Probabilities [2^n, K] for every coalition of feature groups (absent group -> 0)."""
    T, F = x_std.shape
    X = np.repeat(x_std[None], len(Z), 0)
    for gi, sl in enumerate(FEATURE_GROUPS.values()):
        X[~Z[:, gi], :, sl] = 0.0
    X = torch.from_numpy(X)
    L = torch.full((len(Z),), T)
    return torch.softmax(model(X, L), -1).numpy()


def lstm_group_shap(variant: str, df: pd.DataFrame, feats: list[np.ndarray], files: list[str],
                    seed: int = 0) -> pd.DataFrame:
    Z = coalitions(len(GROUP_NAMES))
    rows = []
    idx_of = {f: i for i, f in enumerate(df.file)}
    models = {}
    for n, fname in enumerate(files):
        i = idx_of[fname]
        fold = int(df.fold.iloc[i])
        if fold not in models:
            models[fold] = load_model(path("checkpoints", variant, f"fold{fold}_seed{seed}.pt"))
        m, st = models[fold]
        x = lstm_input(feats[i], st)
        v = lstm_group_values(m, x, Z)                  # [128, K]
        phi = shapley_from_values(Z, v)                                    # [7, K]
        y = int(df.label.iloc[i]); p = int(v[-1].argmax())
        rows.append({"file": fname, "y": y, "pred": p, "p_full": float(v[-1, p]), "p_empty": float(v[0, p]),
                     **{f"phi_pred::{g}": phi[k, p] for k, g in enumerate(GROUP_NAMES)},
                     **{f"phi_true::{g}": phi[k, y] for k, g in enumerate(GROUP_NAMES)}})
        if n % 100 == 0:
            log.info("  group SHAP %d / %d", n, len(files))
    return pd.DataFrame(rows)


def kernel_shap_check(variant: str, df: pd.DataFrame, feats, fname: str, seed: int = 0) -> dict:
    """Cross-check exact group Shapley values against shap.KernelExplainer for one clip."""
    import shap
    i = int(np.where(df.file == fname)[0][0])
    fold = int(df.fold.iloc[i])
    m, st = load_model(path("checkpoints", variant, f"fold{fold}_seed{seed}.pt"))
    x = lstm_input(feats[i], st)
    Z = coalitions(len(GROUP_NAMES))
    v = lstm_group_values(m, x, Z)
    p = int(v[-1].argmax())
    ours = shapley_from_values(Z, v)[:, p]

    def f(masks):
        return lstm_group_values(m, x, masks.astype(bool))[:, p]
    ex = shap.KernelExplainer(f, np.zeros((1, len(GROUP_NAMES))))
    ks = ex.shap_values(np.ones((1, len(GROUP_NAMES))), nsamples=2 ** len(GROUP_NAMES), silent=True)
    ks = np.asarray(ks).reshape(-1)
    return {"file": fname, "exact": ours.tolist(), "kernel_shap": ks.tolist(),
            "max_abs_diff": float(np.abs(ours - ks).max()), "efficiency_sum": float(ours.sum()),
            "f_full_minus_f_empty": float(v[-1, p] - v[0, p])}


# --------------------------------------------------------------------------- Integrated gradients
def integrated_gradients(model, x_std: np.ndarray, target: int, steps: int = 32) -> np.ndarray:
    model.train(False)
    # cuDNN-style RNN backward requires train mode on some backends; CPU eval-mode backward is fine
    x = torch.from_numpy(x_std)[None]
    alphas = torch.linspace(1.0 / steps, 1.0, steps)[:, None, None]
    X = (alphas * x).requires_grad_(True)                # baseline = 0 (training mean)
    L = torch.full((steps,), x.shape[1])
    out = torch.softmax(model(X, L), -1)[:, target].sum()
    out.backward()
    grads = X.grad.mean(0).numpy()
    return grads * x_std                                  # [T, F]


# --------------------------------------------------------------------------- band filtering
def band_filter(y: np.ndarray, keep: np.ndarray, bands, sr: int = 16000) -> np.ndarray:
    Y = np.fft.rfft(y)
    freqs = np.fft.rfftfreq(len(y), 1 / sr)
    mask = np.zeros_like(freqs, dtype=bool)
    for k, (lo, hi) in enumerate(bands):
        if keep[k]:
            mask |= (freqs >= lo) & (freqs < hi if hi < sr / 2 else freqs <= hi)
    return np.fft.irfft(Y * mask, n=len(y)).astype(np.float32)


class Explainable:
    """Unified waveform -> probabilities interface for both models (fold-specific)."""

    def __init__(self, variant: str, kind: str, cfg: dict, seed: int = 0, encoder=None):
        self.variant, self.kind, self.cfg, self.seed = variant, kind, cfg, seed
        self.models = {}
        self.encoder = encoder

    def _model(self, fold):
        if fold not in self.models:
            self.models[fold] = load_model(path("checkpoints", self.variant, f"fold{fold}_seed{self.seed}.pt"))
        return self.models[fold]

    @torch.no_grad()
    def __call__(self, waves: list[np.ndarray], fold: int) -> np.ndarray:
        m, st = self._model(fold)
        if self.kind == "lstm":
            xs = []
            for w in waves:
                w = w if np.abs(w).max() > 1e-6 else w + 1e-6 * np.random.default_rng(0).standard_normal(len(w)).astype(np.float32)
                full, lm = extract_from_wave(w, self.cfg)
                xs.append(lstm_input(full, st, lm))
            T = max(len(x) for x in xs)
            X = torch.zeros(len(xs), T, xs[0].shape[1])
            for i, x in enumerate(xs):
                X[i, : len(x)] = torch.from_numpy(x)
            L = torch.tensor([len(x) for x in xs])
            return torch.softmax(m(X, L), -1).numpy()
        E = np.concatenate([self.encoder([w]) for w in waves], 0)
        return torch.softmax(m(torch.from_numpy(E)), -1).numpy()


def band_shap(expl: Explainable, df: pd.DataFrame, files: list[str], cfg: dict) -> pd.DataFrame:
    bands = cfg["explainability"]["bands_hz"]
    Z = coalitions(len(bands))
    names = [f"{lo}-{hi} Hz" for lo, hi in bands]
    rows = []
    idx_of = {f: i for i, f in enumerate(df.file)}
    for n, fname in enumerate(files):
        i = idx_of[fname]
        y = load_audio(path(df.path.iloc[i]), cfg)
        waves = [band_filter(y, z, bands) for z in Z]
        v = expl(waves, int(df.fold.iloc[i]))                              # [32, K]
        phi = shapley_from_values(Z, v)
        lab = int(df.label.iloc[i]); p = int(v[-1].argmax())
        rows.append({"file": fname, "y": lab, "pred": p, **{f"phi_pred::{b}": phi[k, p] for k, b in enumerate(names)},
                     **{f"phi_true::{b}": phi[k, lab] for k, b in enumerate(names)}})
        if n % 40 == 0:
            log.info("  band SHAP [%s] %d / %d", expl.variant, n, len(files))
    return pd.DataFrame(rows)


def time_occlusion(expl: Explainable, y: np.ndarray, fold: int, cfg: dict, target: int | None = None):
    sr = cfg["data"]["sample_rate"]
    win = int(cfg["explainability"]["occlusion_ms"] / 1000 * sr)
    hop = win // 2
    starts = list(range(0, max(len(y) - win, 0) + 1, hop))
    # fill occluded windows with noise at the clip's own noise floor (RMS of its quietest 10% of 25 ms
    # frames) rather than digital zeros, which never occur in real recordings and would push the
    # input off the data distribution
    fl = 400
    n = max(len(y) // fl, 1)
    e = np.sqrt(np.mean(y[: n * fl].reshape(n, fl) ** 2, axis=1)) if len(y) >= fl else np.array([np.sqrt(np.mean(y ** 2))])
    floor = float(np.percentile(e, 10))
    rng = np.random.default_rng(0)
    waves = [y]
    for s in starts:
        w = y.copy(); w[s: s + win] = rng.standard_normal(len(w[s: s + win])).astype(np.float32) * floor
        waves.append(w)
    P = expl(waves, fold)
    t = int(P[0].argmax()) if target is None else target
    drop = P[0, t] - P[1:, t]
    centres = (np.array(starts) + win / 2) / sr
    return centres, drop, P[0]
