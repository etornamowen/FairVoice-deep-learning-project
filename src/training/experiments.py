"""Speaker-independent K-fold experiment runner for all model variants.

Every variant is trained K folds x S seeds on identical speaker folds; test-fold predictions
are concatenated into out-of-fold (OOF) predictions covering all 91 speakers exactly once per seed.
Outputs (per variant name):
  results/predictions/<name>.csv          OOF probabilities and predictions per seed
  results/experiment_logs/<name>_history.csv   per-epoch curves for every fold/seed
  checkpoints/<name>/fold<k>_seed<s>.pt  best-on-validation weights (+ normalisation stats)
  results/metrics/<name>_run.json        configuration, timing and model size
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from src.data.crema_d import fold_indices
from src.features.acoustic import FEATURE_SETS
from src.mitigation.methods import group_ids, sample_weights
from src.models.architectures import EmbeddingClassifier, LSTMClassifier, count_params
from src.training.trainer import (EmbData, SeqData, TrainConfig, collate_emb, collate_seq, fit,
                                  predict)
from src.utils.common import EMOTIONS, get_device, get_logger, path, save_json, set_seed

log = get_logger("experiments")


def _select(seqs, cols):
    return [s[:, cols] for s in seqs]


def _cmn(x: np.ndarray, cols: list[int]) -> np.ndarray:
    x = x.copy()
    x[:, cols] -= x[:, cols].mean(0, keepdims=True)
    return x


def standardise_stats(seqs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    cat = np.concatenate(seqs, 0)
    return cat.mean(0).astype(np.float32), (cat.std(0) + 1e-5).astype(np.float32)


def speaker_normalise(inputs, df: pd.DataFrame, kind: str, n_enrol: int | None = None, seed: int = 0):
    """Speaker-level feature normalisation (unsupervised, label-free): z-score every clip with the
    mean/std of clips of the same speaker. Removes speaker-specific offsets such as habitual pitch,
    loudness and timbre. At test time it needs unlabelled audio of the test speaker.

    n_enrol=None uses all of the speaker's clips (an optimistic upper bound on CREMA-D, where each
    actor's clips are emotion-balanced); n_enrol=k uses k randomly drawn "enrolment" clips only."""
    rng = np.random.default_rng(seed)
    out = list(inputs) if kind == "lstm" else inputs.copy()
    for s, g in df.groupby("speaker").groups.items():
        g = np.asarray(g)
        ref = rng.choice(g, size=min(n_enrol, len(g)), replace=False) if n_enrol else g
        if kind == "lstm":
            cat = np.concatenate([inputs[i] for i in ref], 0)
            mu, sd = cat.mean(0), cat.std(0) + 1e-5
            for i in g:
                out[i] = ((inputs[i] - mu) / sd).astype(np.float32)
        else:
            mu, sd = inputs[ref].mean(0), inputs[ref].std(0) + 1e-5
            out[g] = (inputs[g] - mu) / sd
    return out


def _mitigation_setup(df, idx, mitigation):
    if not mitigation or mitigation["method"] == "speaker_norm":
        return None, None, 1
    attr, method = mitigation["attribute"], mitigation["method"]
    g_all, n_groups = group_ids(df, attr, with_class=mitigation.get("with_class", False))
    w = sample_weights(g_all[idx["train"]], df.label.to_numpy()[idx["train"]], method) \
        if method in ("reweigh_kc", "group_balance") else None
    return w, g_all[idx["train"]], n_groups


def run_cv(name: str, kind: str, df: pd.DataFrame, spk: pd.DataFrame, cfg: dict, inputs,
           seeds: list[int] | None = None, feature_set: str = "full", layer_mode="weighted",
           mitigation: dict | None = None, overrides: dict | None = None, force: bool = False,
           folds: list[int] | None = None) -> pd.DataFrame:
    """kind: 'lstm' (inputs = ragged frame features or log-mels) or 'emb' (inputs = [N,L,D])."""
    pred_file = path("results", "predictions", f"{name}.csv")
    if pred_file.exists() and not force:
        log.info("[%s] cached predictions found, skipping training", name)
        return pd.read_csv(pred_file)
    seeds = seeds if seeds is not None else cfg["project"]["seeds"]
    folds = folds if folds is not None else list(range(cfg["splits"]["n_folds"]))
    device = get_device(cfg["project"]["device"])
    mc = dict(cfg["lstm"] if kind == "lstm" else cfg["transformer"])
    mc.update(overrides or {})
    y_all = df.label.to_numpy()
    cmn_cols = []
    if mitigation and mitigation["method"] == "speaker_norm":
        inputs = speaker_normalise(inputs, df, kind, n_enrol=mitigation.get("n_enrol"))
    if kind == "lstm":
        seqs_all = inputs if feature_set == "logmel" else _select(inputs, FEATURE_SETS[feature_set])
        n_feat = seqs_all[0].shape[1]
        if mc.get("cmn"):   # utterance-level cepstral mean normalisation (removes speaker/channel offsets)
            cmn_cols = list(range(min(40, n_feat))) if feature_set != "logmel" else list(range(n_feat))
            seqs_all = [_cmn(x, cmn_cols) for x in seqs_all]
    ckdir = path("checkpoints", name)
    ckdir.mkdir(parents=True, exist_ok=True)
    rows, hists, n_params, t_start = [], [], None, time.perf_counter()
    for seed in seeds:
        for f in folds:
            set_seed(seed * 100 + f)
            idx = fold_indices(df, spk, f)
            w, g_tr, n_groups = _mitigation_setup(df, idx, mitigation)
            objective = "groupdro" if mitigation and mitigation["method"] == "groupdro" else "erm"
            tc = TrainConfig(lr=mc["lr"], weight_decay=mc["weight_decay"], batch_size=mc["batch_size"],
                             max_epochs=mc["max_epochs"], patience=mc["patience"], objective=objective,
                             dro_eta=cfg["mitigation"]["groupdro_eta"], n_groups=n_groups)
            if kind == "lstm":
                tr = [seqs_all[i] for i in idx["train"]]
                mu, sd = standardise_stats(tr)          # training-fold statistics only
                norm = lambda ids: [(seqs_all[i] - mu) / sd for i in ids]
                ds_tr = SeqData(norm(idx["train"]), y_all[idx["train"]], w, g_tr, train=True,
                                time_mask=mc.get("time_mask", 0), feat_mask=mc.get("feat_mask", 0))
                ds_va = SeqData(norm(idx["val"]), y_all[idx["val"]])
                ds_te = SeqData(norm(idx["test"]), y_all[idx["test"]])
                model = LSTMClassifier(n_feat, len(EMOTIONS), mc["hidden_size"], mc["num_layers"],
                                       mc["bidirectional"], mc["dropout"])
                collate, extra = collate_seq, {"mu": mu, "sd": sd, "feature_set": feature_set, "cmn_cols": cmn_cols}
            else:
                E = inputs
                ds_tr = EmbData(E[idx["train"]], y_all[idx["train"]], w, g_tr)
                ds_va = EmbData(E[idx["val"]], y_all[idx["val"]])
                ds_te = EmbData(E[idx["test"]], y_all[idx["test"]])
                model = EmbeddingClassifier(E.shape[1], E.shape[2], len(EMOTIONS), mc["hidden"],
                                            mc["dropout"], layer_mode)
                collate, extra = collate_emb, {"layer_mode": layer_mode}
            n_params = count_params(model)
            model, hist = fit(model, ds_tr, ds_va, collate, tc, device, tag=f"{name} seed{seed} fold{f}")
            for h in hist:
                h.update({"seed": seed, "fold": f})
            hists.extend(hist)
            tl = torch.utils.data.DataLoader(ds_te, batch_size=256, shuffle=False, collate_fn=collate)
            probs, ys = predict(model, tl, device)
            sub = pd.DataFrame(probs, columns=[f"p_{e}" for e in EMOTIONS])
            sub.insert(0, "file", df.file.to_numpy()[idx["test"]])
            sub.insert(1, "seed", seed)
            sub.insert(2, "fold", f)
            sub.insert(3, "y", ys)
            sub.insert(4, "pred", probs.argmax(1))
            rows.append(sub)
            state = {"state_dict": model.cpu().state_dict(), "kind": kind, "n_features": n_feat if kind == "lstm" else None,
                     "config": mc, "fold": f, "seed": seed, **extra}
            if kind == "emb":
                state["emb_shape"] = list(inputs.shape[1:])
            torch.save(state, ckdir / f"fold{f}_seed{seed}.pt")
    preds = pd.concat(rows, ignore_index=True)
    pred_file.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(pred_file, index=False)
    pd.DataFrame(hists).to_csv(path("results", "experiment_logs", f"{name}_history.csv"), index=False)
    save_json({"name": name, "kind": kind, "feature_set": feature_set, "layer_mode": str(layer_mode),
               "mitigation": mitigation, "seeds": seeds, "folds": folds, "trainable_params": n_params,
               "train_seconds_total": time.perf_counter() - t_start, "config": mc, "device": str(device)},
              path("results", "metrics", f"{name}_run.json"))
    return preds


def lstm_input(raw_full: np.ndarray, st: dict, logmel: np.ndarray | None = None) -> np.ndarray:
    """Exactly the training-time transform for one clip: feature-set selection -> CMN -> z-score."""
    x = logmel if st["feature_set"] == "logmel" else raw_full[:, FEATURE_SETS[st["feature_set"]]]
    if st.get("cmn_cols"):
        x = _cmn(x, st["cmn_cols"])
    return ((x - st["mu"]) / st["sd"]).astype(np.float32)


def load_model(ckpt_path) -> tuple[torch.nn.Module, dict]:
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mc = st["config"]
    if st["kind"] == "lstm":
        m = LSTMClassifier(st["n_features"], len(EMOTIONS), mc["hidden_size"], mc["num_layers"],
                           mc["bidirectional"], mc["dropout"])
    else:
        L, D = st["emb_shape"]
        m = EmbeddingClassifier(L, D, len(EMOTIONS), mc["hidden"], mc["dropout"], st["layer_mode"])
    m.load_state_dict(st["state_dict"])
    return m.eval(), st
