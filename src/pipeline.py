"""Pipeline stages. Each stage is idempotent: it reuses cached artefacts unless forced.

Stage order (run_pipeline.py):
  data -> eda -> features -> embeddings -> train_lstm -> train_transformer -> evaluate
  -> errors -> fairness -> explain -> mitigate -> robustness -> summary
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.utils.common import EMOTIONS, get_logger, load_json, path, save_json

log = get_logger("pipeline")

# --------------------------------------------------------------------------- experiment registry
# name -> (kind, inputs key, kwargs). Main models use all seeds; ablations use seed 0 only.
MAIN = {
    "lstm_full": ("lstm", "acoustic", {"feature_set": "full"}),
    "wavlm_weighted": ("emb", "wavlm", {"layer_mode": "weighted"}),
    "wav2vec2_weighted": ("emb", "wav2vec2", {"layer_mode": "weighted"}),
}
ABLATIONS = {
    "lstm_mfcc": ("lstm", "acoustic", {"feature_set": "mfcc"}),
    "lstm_mfcc_delta": ("lstm", "acoustic", {"feature_set": "mfcc_delta"}),
    "lstm_logmel": ("lstm", "logmel", {"feature_set": "logmel"}),
    "wavlm_last": ("emb", "wavlm", {"layer_mode": "last"}),
    "wav2vec2_last": ("emb", "wav2vec2", {"layer_mode": "last"}),
}
DISPLAY = {"lstm_full": "LSTM", "wavlm_weighted": "WavLM", "wav2vec2_weighted": "wav2vec2"}


class Ctx:
    """Lazily loaded shared state (manifest, folds, features, embeddings)."""

    def __init__(self, cfg: dict, force: bool = False):
        self.cfg, self.force = cfg, force
        self._df = self._spk = self._feats = None
        self._emb = {}

    @property
    def df(self) -> pd.DataFrame:
        if self._df is None:
            from src.data.crema_d import prepare
            self._df, self._spk = prepare(self.cfg)
        return self._df

    @property
    def spk(self) -> pd.DataFrame:
        _ = self.df
        return self._spk

    @property
    def feats(self) -> dict:
        if self._feats is None:
            from src.features.acoustic import extract_all
            self._feats = extract_all(self.df, self.cfg)
        return self._feats

    def emb(self, backbone: str) -> np.ndarray:
        if backbone not in self._emb:
            from src.features.embeddings import extract_embeddings
            self._emb[backbone] = extract_embeddings(self.df, self.cfg, backbone)
        return self._emb[backbone]

    def inputs(self, key: str):
        if key == "acoustic":
            return self.feats["full"]
        if key == "logmel":
            return self.feats["logmel"]
        return self.emb(key)

    def preds(self, name: str) -> pd.DataFrame:
        return pd.read_csv(path("results", "predictions", f"{name}.csv"))


# --------------------------------------------------------------------------- stages
def stage_data(ctx: Ctx):
    from src.data.crema_d import ensure_dataset, prepare
    ensure_dataset(ctx.cfg, download=True)
    ctx._df, ctx._spk = prepare(ctx.cfg, force=ctx.force)
    rep = load_json(path(ctx.cfg["data"]["processed_dir"], "split_report.json"))
    log.info("split report: %s", {k: v for k, v in rep.items() if k != "excluded"})


def stage_eda(ctx: Ctx):
    from src.evaluation.eda import run_eda
    run_eda(ctx.df, ctx.cfg, ctx.feats)


def stage_features(ctx: Ctx):
    f = ctx.feats
    log.info("acoustic features: %d clips, dim %d, median %d frames", len(f["full"]), f["full"][0].shape[1],
             int(np.median([len(x) for x in f["full"]])))


def stage_embeddings(ctx: Ctx):
    for b in ctx.cfg["transformer"]["backbones"]:
        e = ctx.emb(b)
        log.info("%s embeddings: %s", b, e.shape)


def _train(ctx: Ctx, names: dict, seeds=None):
    from src.training.experiments import run_cv
    for name, (kind, key, kw) in names.items():
        run_cv(name, kind, ctx.df, ctx.spk, ctx.cfg, ctx.inputs(key), seeds=seeds, force=ctx.force, **kw)


def stage_train_lstm(ctx: Ctx):
    _train(ctx, {k: v for k, v in MAIN.items() if v[0] == "lstm"})
    _train(ctx, {k: v for k, v in ABLATIONS.items() if v[0] == "lstm"}, seeds=[0])


def stage_train_transformer(ctx: Ctx):
    _train(ctx, {k: v for k, v in MAIN.items() if v[0] == "emb"})
    _train(ctx, {k: v for k, v in ABLATIONS.items() if v[0] == "emb"}, seeds=[0])


def stage_evaluate(ctx: Ctx):
    from src.evaluation.reporting import evaluate_all
    evaluate_all(ctx, MAIN, ABLATIONS, DISPLAY)


def available(names) -> list[str]:
    """Main models whose out-of-fold predictions exist (all of them after a full run)."""
    out = [n for n in names if path("results", "predictions", f"{n}.csv").exists()]
    missing = [n for n in names if n not in out]
    if missing:
        log.warning("no predictions yet for %s; they are skipped in this stage", missing)
    return out


def stage_errors(ctx: Ctx):
    from src.evaluation.error_analysis import run_error_analysis
    run_error_analysis(ctx, {n: MAIN[n] for n in available(MAIN)}, DISPLAY)


def stage_fairness(ctx: Ctx):
    from src.fairness.report import run_fairness
    run_fairness(ctx, available(MAIN), DISPLAY, tag="baseline")


def stage_explain(ctx: Ctx):
    from src.explainability.run import run_explainability
    run_explainability(ctx)


def stage_mitigate(ctx: Ctx):
    from src.mitigation.run import run_mitigation
    run_mitigation(ctx)


def stage_robustness(ctx: Ctx):
    from src.evaluation.robustness import run_robustness
    run_robustness(ctx)


def stage_summary(ctx: Ctx):
    from src.evaluation.reporting import consolidate
    consolidate(ctx)


STAGES = {
    "data": stage_data, "eda": stage_eda, "features": stage_features, "embeddings": stage_embeddings,
    "train_lstm": stage_train_lstm, "train_transformer": stage_train_transformer, "evaluate": stage_evaluate,
    "errors": stage_errors, "fairness": stage_fairness, "explain": stage_explain, "mitigate": stage_mitigate,
    "robustness": stage_robustness, "summary": stage_summary,
}


def run(cfg: dict, stages: list[str] | None = None, force: bool = False):
    ctx = Ctx(cfg, force=force)
    stages = stages or list(STAGES)
    timings = {}
    for s in stages:
        log.info("=" * 20 + f" stage: {s} " + "=" * 20)
        t0 = time.perf_counter()
        STAGES[s](ctx)
        timings[s] = round(time.perf_counter() - t0, 1)
        log.info("stage %s finished in %.1fs", s, timings[s])
    prev = path("results", "metrics", "pipeline_timings.json")
    allt = load_json(prev) if prev.exists() else {}
    allt.update(timings)
    save_json(allt, prev)
    return ctx
