"""Generic training loop shared by Model A and Model B (and by the mitigation variants).

* early stopping and checkpoint selection on validation macro-F1 (never on test data)
* optional per-sample weights (reweighting mitigation)
* optional Group DRO objective (Sagawa et al., 2020) over supplied group ids
* per-epoch history (loss / accuracy / macro-F1 for train and validation)
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from src.utils.common import get_logger

log = get_logger("train")


# --------------------------------------------------------------------------- datasets
class SeqData(torch.utils.data.Dataset):
    """Variable-length frame sequences (already standardised) for the LSTM."""

    def __init__(self, seqs: list[np.ndarray], y: np.ndarray, w: np.ndarray | None = None,
                 g: np.ndarray | None = None, train: bool = False, time_mask: int = 0, feat_mask: int = 0):
        self.seqs, self.y = seqs, y
        self.w = w if w is not None else np.ones(len(y), dtype=np.float32)
        self.g = g if g is not None else np.zeros(len(y), dtype=np.int64)
        self.train, self.tm, self.fm = train, time_mask, feat_mask

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.seqs[i].copy()
        if self.train:                               # SpecAugment-style masking (training only)
            T, Fd = x.shape
            if self.tm and T > 2 * self.tm:
                t0 = np.random.randint(0, T - self.tm)
                x[t0: t0 + np.random.randint(1, self.tm + 1)] = 0.0
            if self.fm:
                f0 = np.random.randint(0, Fd - self.fm)
                x[:, f0: f0 + np.random.randint(1, self.fm + 1)] = 0.0
        return torch.from_numpy(x), int(self.y[i]), float(self.w[i]), int(self.g[i])


PAD_MULTIPLE = 48   # pad T up to a multiple of 48 frames: bounds the number of distinct tensor
                    # shapes, so Apple-MPS graphs are compiled once per shape and then reused.
                    # Padding is masked everywhere, so results do not depend on it.


def collate_seq(batch):
    xs, ys, ws, gs = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs])
    T = int(-(-int(lengths.max()) // PAD_MULTIPLE) * PAD_MULTIPLE)
    X = torch.zeros(len(xs), T, xs[0].shape[1])
    for i, x in enumerate(xs):
        X[i, : len(x)] = x
    return X, lengths, torch.tensor(ys), torch.tensor(ws, dtype=torch.float32), torch.tensor(gs)


class BucketBatchSampler(torch.utils.data.Sampler):
    """Batches of similar-length sequences (less padding, faster); order of batches is random.

    Lengths are jittered before sorting so batch composition changes every epoch."""

    def __init__(self, lengths: np.ndarray, batch_size: int, seed: int = 0):
        self.lengths, self.bs = np.asarray(lengths, float), batch_size
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        noisy = self.lengths * self.rng.uniform(0.85, 1.15, len(self.lengths))
        order = np.argsort(noisy)
        batches = [order[i: i + self.bs].tolist() for i in range(0, len(order), self.bs)]
        self.rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return (len(self.lengths) + self.bs - 1) // self.bs


class EmbData(torch.utils.data.Dataset):
    def __init__(self, E: np.ndarray, y: np.ndarray, w=None, g=None, **_):
        self.E = torch.from_numpy(E)
        self.y = torch.from_numpy(y.astype(np.int64))
        self.w = torch.from_numpy((w if w is not None else np.ones(len(y))).astype(np.float32))
        self.g = torch.from_numpy((g if g is not None else np.zeros(len(y))).astype(np.int64))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.E[i], self.y[i], self.w[i], self.g[i]


def collate_emb(batch):
    E, y, w, g = zip(*batch)
    return torch.stack(E), None, torch.stack(y), torch.stack(w), torch.stack(g)


# --------------------------------------------------------------------------- loop
@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 40
    patience: int = 8
    objective: str = "erm"            # erm | groupdro
    dro_eta: float = 0.01
    n_groups: int = 1
    label_smoothing: float = 0.0
    history: list = field(default_factory=list)


@torch.no_grad()
def predict(model: nn.Module, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, ys = [], []
    for X, L, y, _, _ in loader:
        out = model(X.to(device), L) if L is not None else model(X.to(device))
        probs.append(torch.softmax(out.float(), -1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def fit(model: nn.Module, train_ds, val_ds, collate, tc: TrainConfig, device, tag: str = ""):
    """Train with early stopping on validation macro-F1; returns (best_model, history)."""
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    if isinstance(train_ds, SeqData):
        bs = BucketBatchSampler([len(x) for x in train_ds.seqs], tc.batch_size, seed=int(torch.initial_seed()) % 2**31)
        tl = torch.utils.data.DataLoader(train_ds, batch_sampler=bs, collate_fn=collate)
    else:
        tl = torch.utils.data.DataLoader(train_ds, batch_size=tc.batch_size, shuffle=True, collate_fn=collate)
    vl = torch.utils.data.DataLoader(val_ds, batch_size=256, shuffle=False, collate_fn=collate)
    q = torch.ones(tc.n_groups, device=device) / tc.n_groups          # Group DRO weights
    best, best_state, bad, hist = -1.0, None, 0, []
    t0 = time.perf_counter()
    for ep in range(1, tc.max_epochs + 1):
        model.train()
        tot, n, correct, preds, trues = 0.0, 0, 0, [], []
        for X, L, y, w, g in tl:
            X, y, w, g = X.to(device), y.to(device), w.to(device), g.to(device)
            out = model(X, L) if L is not None else model(X)
            losses = F.cross_entropy(out, y, reduction="none", label_smoothing=tc.label_smoothing)
            if tc.objective == "groupdro":
                # per-group mean loss in this batch, exponentiated-gradient update of q
                gl = torch.zeros(tc.n_groups, device=device)
                cnt = torch.zeros(tc.n_groups, device=device)
                gl.index_add_(0, g, losses)
                cnt.index_add_(0, g, torch.ones_like(losses))
                present = cnt > 0
                gl = torch.where(present, gl / cnt.clamp(min=1), torch.zeros_like(gl))
                with torch.no_grad():
                    q = q * torch.exp(tc.dro_eta * gl.detach() * present)
                    q = q / q.sum()
                loss = (q * gl).sum()
            else:
                loss = (losses * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += losses.detach().mean().item() * len(y)
            n += len(y)
            p = out.argmax(-1)
            correct += int((p == y).sum())
            preds.append(p.cpu().numpy()); trues.append(y.cpu().numpy())
        tr_f1 = f1_score(np.concatenate(trues), np.concatenate(preds), average="macro")
        vp, vy = predict(model, vl, device)
        v_loss = float(F.nll_loss(torch.log(torch.from_numpy(vp) + 1e-9), torch.from_numpy(vy)))
        v_acc = float((vp.argmax(1) == vy).mean())
        v_f1 = float(f1_score(vy, vp.argmax(1), average="macro"))
        sched.step(v_f1)
        rec = {"epoch": ep, "train_loss": tot / n, "train_acc": correct / n, "train_f1": float(tr_f1),
               "val_loss": v_loss, "val_acc": v_acc, "val_f1": v_f1, "lr": opt.param_groups[0]["lr"]}
        hist.append(rec)
        if v_f1 > best:
            best, bad = v_f1, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
        if bad >= tc.patience:
            break
    model.load_state_dict(best_state)
    log.info("%s: %d epochs, best val macro-F1 %.4f (%.1fs)", tag, len(hist), best, time.perf_counter() - t0)
    return model, hist
