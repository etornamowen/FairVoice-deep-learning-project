"""Unit tests for correctness-critical components (run: python -m pytest tests -q)."""
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.explainability.xai import band_filter, coalitions, shapley_from_values  # noqa: E402
from src.fairness.groupwise import cm_metrics  # noqa: E402
from src.mitigation.methods import sample_weights  # noqa: E402
from src.utils.common import load_config, path  # noqa: E402


def test_shapley_additive_game_is_exact():
    # for an additive game v(S) = sum_{i in S} a_i, Shapley value of i is a_i
    a = np.array([0.3, -0.1, 0.5, 0.2])
    Z = coalitions(4)
    v = (Z * a).sum(1)
    assert np.allclose(shapley_from_values(Z, v), a)


def test_shapley_efficiency_and_symmetry():
    rng = np.random.default_rng(0)
    Z = coalitions(5)
    v = rng.normal(size=len(Z))
    v[0] = 0.0
    phi = shapley_from_values(Z, v)
    assert np.isclose(phi.sum(), v[-1] - v[0])                       # efficiency
    # symmetric game: v depends only on |S| -> all players equal
    v2 = np.array([z.sum() ** 2 for z in Z], float)
    p2 = shapley_from_values(Z, v2)
    assert np.allclose(p2, p2[0])


def test_band_filter_partition_reconstructs_signal():
    bands = [[0, 300], [300, 1000], [1000, 2000], [2000, 4000], [4000, 8000]]
    y = np.random.default_rng(1).normal(size=16000).astype(np.float32)
    parts = sum(band_filter(y, np.eye(5, dtype=bool)[k], bands) for k in range(5))
    assert np.allclose(parts, y, atol=1e-4)
    assert np.allclose(band_filter(y, np.zeros(5, bool), bands), 0)


def test_reweighing_makes_group_and_label_independent():
    rng = np.random.default_rng(0)
    g = rng.integers(0, 3, 3000)
    y = np.where(rng.random(3000) < 0.2 + 0.2 * g, 1, 0)             # label depends on group
    w = sample_weights(g, y, "reweigh_kc")
    for gi in range(3):
        pw = w[(g == gi) & (y == 1)].sum() / w[g == gi].sum()
        assert abs(pw - (w[y == 1].sum() / w.sum())) < 1e-6


def test_cm_metrics_matches_sklearn():
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 6, 500), rng.integers(0, 6, 500)
    m = cm_metrics(confusion_matrix(y, p, labels=range(6)).astype(float))
    assert np.isclose(m["accuracy"], accuracy_score(y, p))
    assert np.isclose(m["macro_f1"], f1_score(y, p, average="macro"))


@pytest.mark.skipif(not path("data", "processed", "manifest.csv").exists(), reason="dataset not prepared")
def test_folds_are_speaker_disjoint_and_cover_everyone():
    from src.data.crema_d import fold_indices
    cfg = load_config()
    df = pd.read_csv(path("data", "processed", "manifest.csv"))
    spk = pd.read_csv(path("data", "processed", "speaker_folds.csv"))
    seen_test = set()
    for f in range(cfg["splits"]["n_folds"]):
        idx = fold_indices(df, spk, f)
        s = {k: set(df.speaker.iloc[v]) for k, v in idx.items()}
        assert not (s["train"] & s["val"]) and not (s["train"] & s["test"]) and not (s["val"] & s["test"])
        assert not (seen_test & s["test"])
        seen_test |= s["test"]
    assert seen_test == set(df.speaker)


def test_masked_bilstm_matches_packed_lstm():
    import torch
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
    from src.models.architectures import MaskedBiLSTM
    torch.manual_seed(0)
    m = MaskedBiLSTM(8, 16, 2, True, 0.0).eval()
    ref = torch.nn.LSTM(8, 16, 2, batch_first=True, bidirectional=True).eval()
    # copy weights: ref layer l forward <- fw[l], reverse <- bw[l]
    with torch.no_grad():
        for l in range(2):
            for n in ["weight_ih", "weight_hh", "bias_ih", "bias_hh"]:
                getattr(ref, f"{n}_l{l}").copy_(getattr(m.fw[l], f"{n}_l0"))
                getattr(ref, f"{n}_l{l}_reverse").copy_(getattr(m.bw[l], f"{n}_l0"))
    x = torch.randn(4, 12, 8)
    L = torch.tensor([12, 7, 3, 10])
    out = m(x, L)
    h, _ = ref(pack_padded_sequence(x, L, batch_first=True, enforce_sorted=False))
    h, _ = pad_packed_sequence(h, batch_first=True, total_length=12)
    for i, n in enumerate(L):
        assert torch.allclose(out[i, :n], h[i, :n], atol=1e-5)
