"""Frozen self-supervised transformer embeddings for Model B.

For each clip the preprocessed waveform (same `load_audio` as the LSTM) is passed through a
frozen pretrained encoder (WavLM-Base+ or wav2vec 2.0 Base) and the hidden states of *every*
transformer layer (CNN-projection output + 12 layers = 13) are mean-pooled over time.
The cache has shape [N, 13, 768] (float16). The classifier later learns a softmax-weighted
combination of layers (SUPERB-style), so no single layer has to be chosen by hand.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.data.crema_d import load_audio
from src.utils.common import get_device, get_logger, path

log = get_logger("embeddings")


class FrozenEncoder:
    """Thin wrapper: waveform(s) -> per-layer mean-pooled embeddings [B, L, D]."""

    def __init__(self, model_id: str, device: torch.device | None = None):
        from transformers import AutoFeatureExtractor, AutoModel
        self.device = device or get_device()
        self.fe = AutoFeatureExtractor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model_id = model_id
        self.n_params = sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def __call__(self, waves: list[np.ndarray]) -> np.ndarray:
        inp = self.fe(waves, sampling_rate=16000, return_tensors="pt", padding=True,
                      return_attention_mask=True)
        x = inp["input_values"].to(self.device)
        am = inp["attention_mask"].to(self.device)
        out = self.model(x, attention_mask=am, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=1)               # [B, L, T', D]
        # frame-level mask from sample-level mask
        frame_len = self.model._get_feat_extract_output_lengths(am.sum(-1))
        T = hs.shape[2]
        m = (torch.arange(T, device=hs.device)[None, :] < frame_len[:, None]).float()  # [B, T']
        pooled = (hs * m[:, None, :, None]).sum(2) / m.sum(1)[:, None, None]
        return pooled.float().cpu().numpy()


def extract_embeddings(df: pd.DataFrame, cfg: dict, backbone: str, force: bool = False,
                       batch_size: int = 1, tag: str = "", waves_fn=None) -> np.ndarray:
    """Extract (or load cached) [N, L, D] embeddings for all clips."""
    model_id = cfg["transformer"]["backbones"][backbone]
    out = path(cfg["data"]["processed_dir"], f"emb_{backbone}{tag}.npz")
    if out.exists() and not force:
        z = np.load(out, allow_pickle=True)
        if list(z["files"]) == df.file.tolist():
            return z["emb"].astype(np.float32)
        log.info("embedding cache does not match manifest; re-extracting")
    enc = FrozenEncoder(model_id, get_device(cfg["project"]["device"]))
    log.info("extracting %s embeddings (%s, %.1fM params) for %d clips on %s",
             backbone, model_id, enc.n_params / 1e6, len(df), enc.device)
    # batch_size=1 by default: base checkpoints use group-norm, so zero-padding would alter
    # the representation; sorting by duration keeps padding minimal if batch_size > 1
    order = np.argsort(df.duration.to_numpy())
    embs = [None] * len(df)
    for b in range(0, len(order), batch_size):
        ids = order[b: b + batch_size]
        waves = [waves_fn(i) if waves_fn else load_audio(path(df.path.iloc[i]), cfg) for i in ids]
        e = enc(waves)
        for j, i in enumerate(ids):
            embs[i] = e[j]
        if b % 1000 < batch_size:
            log.info("  %s: %d / %d", backbone, b, len(df))
    arr = np.stack(embs).astype(np.float16)
    np.savez(out, emb=arr, files=np.array(df.file.tolist()), model_id=model_id)
    return arr.astype(np.float32)
