"""Model A: BiLSTM with attentive pooling over frame-level acoustic features.
Model B: classification head over frozen, layer-weighted transformer embeddings.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AttentivePooling(nn.Module):
    """Additive attention over time: a_t = softmax(w^T tanh(W h_t)); returns sum_t a_t h_t."""

    def __init__(self, dim: int, att_dim: int = 128):
        super().__init__()
        self.proj = nn.Linear(dim, att_dim)
        self.score = nn.Linear(att_dim, 1, bias=False)

    def forward(self, h: torch.Tensor, mask: torch.Tensor):
        s = self.score(torch.tanh(self.proj(h))).squeeze(-1)          # [B, T]
        s = s.masked_fill(~mask, float("-inf"))
        a = torch.softmax(s, dim=-1)
        return (a.unsqueeze(-1) * h).sum(1), a


def reverse_padded(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Reverse each sequence within its own length (padding stays at the end)."""
    B, T = x.shape[:2]
    ar = torch.arange(T, device=x.device)[None, :].expand(B, T)
    L = lengths.to(x.device)[:, None]
    idx = torch.where(ar < L, L - 1 - ar, ar)
    return x.gather(1, idx[:, :, None].expand_as(x))


class MaskedBiLSTM(nn.Module):
    """Stacked bidirectional LSTM that is exact for zero-padded batches.

    The backward direction runs a forward LSTM over each sequence reversed *within its own
    length*, so padding never leaks into valid time steps. This gives the same result as
    pack_padded_sequence while using the fast fused kernel (about 5x faster on Apple MPS).
    """

    def __init__(self, dim: int, hidden: int, layers: int, bidirectional: bool, dropout: float):
        super().__init__()
        self.bi = bidirectional
        self.fw = nn.ModuleList()
        self.bw = nn.ModuleList()
        d = dim
        for _ in range(layers):
            self.fw.append(nn.LSTM(d, hidden, batch_first=True))
            if bidirectional:
                self.bw.append(nn.LSTM(d, hidden, batch_first=True))
            d = hidden * (2 if bidirectional else 1)
        self.drop = nn.Dropout(dropout)
        self.out_dim = d

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        for i in range(len(self.fw)):
            h_f, _ = self.fw[i](x)
            if self.bi:
                h_b, _ = self.bw[i](reverse_padded(x, lengths))
                h = torch.cat([h_f, reverse_padded(h_b, lengths)], -1)
            else:
                h = h_f
            x = self.drop(h) if i < len(self.fw) - 1 else h
        return x


class LSTMClassifier(nn.Module):
    """Input [B, T, F] standardised frame features (10 ms hop) + lengths -> logits [B, C].

    A strided 1-D convolution (kernel 5, stride 3) first maps each 50 ms neighbourhood to a
    `hidden`-d vector at a 30 ms rate (learned frame stacking), then a 2-layer BiLSTM models the
    sequence and additive attention pools it into one utterance vector.
    """

    def __init__(self, n_features: int, n_classes: int = 6, hidden: int = 128, layers: int = 2,
                 bidirectional: bool = True, dropout: float = 0.3, stride: int = 3):
        super().__init__()
        self.stride = stride
        self.front = nn.Conv1d(n_features, hidden, kernel_size=5, stride=stride, padding=2)
        self.front_post = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.lstm = MaskedBiLSTM(hidden, hidden, layers, bidirectional, dropout)
        d = self.lstm.out_dim
        self.pool = AttentivePooling(d)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, n_classes))
        self.last_attention = None

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        lengths = lengths.to(x.device)
        z = self.front_post(self.front(x.transpose(1, 2)).transpose(1, 2))
        Ls = torch.div(lengths - 1, self.stride, rounding_mode="floor") + 1
        h = self.lstm(z, Ls)
        mask = torch.arange(z.shape[1], device=x.device)[None, :] < Ls[:, None]
        pooled, a = self.pool(h, mask)
        self.last_attention = a.detach()
        return self.head(pooled)


class EmbeddingClassifier(nn.Module):
    """Input [B, L, D] per-layer pooled embeddings -> softmax layer weights -> MLP -> logits.

    layer_mode: 'weighted' (learned softmax weights over all L layers), 'last' (final layer only)
    or an int (one fixed layer) - used for the layer ablation.
    """

    def __init__(self, n_layers: int, dim: int, n_classes: int = 6, hidden: int = 256,
                 dropout: float = 0.3, layer_mode: str | int = "weighted"):
        super().__init__()
        self.layer_mode = layer_mode
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def layer_weights(self) -> torch.Tensor:
        return torch.softmax(self.layer_logits, 0)

    def pool_layers(self, e: torch.Tensor) -> torch.Tensor:
        if self.layer_mode == "weighted":
            return (self.layer_weights()[None, :, None] * e).sum(1)
        if self.layer_mode == "last":
            return e[:, -1]
        return e[:, int(self.layer_mode)]

    def forward(self, e: torch.Tensor, lengths=None) -> torch.Tensor:
        return self.head(self.norm(self.pool_layers(e)))


def count_params(m: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable_only)
