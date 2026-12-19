#!/usr/bin/env python
"""Write README.md; the results tables are generated from results/summary.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "results" / "summary.json").read_text())
mm, fb, mi = S["model_metrics"]["models"], S["fairness_baseline"]["models"], S["mitigation"]


def row(n, lab):
    m = mm[n]
    return (f"| {lab} | {m['accuracy']:.3f} ± {m['accuracy_sd']:.3f} | {m['macro_f1']:.3f} ± {m['macro_f1_sd']:.3f} | "
            f"{m['macro_precision']:.3f} | {m['macro_recall']:.3f} | {m['efficiency']['latency_ms_median']:.0f} |")


fair_rows = []
for n, lab in [("lstm_full", "LSTM"), ("wavlm_weighted", "WavLM"), ("wav2vec2_weighted", "wav2vec2")]:
    d = fb[n]["disparity"]
    fair_rows.append(f"| {lab} | " + " | ".join(f"{d[a]['acc_gap']['value']:.3f} (p={d[a]['acc_gap']['p_perm']:.2f})"
                                                for a in ["Sex", "AgeGroup", "Race", "Ethnicity"])
                     + f" | {fb[n]['speaker']['acc_min']:.2f}–{fb[n]['speaker']['acc_max']:.2f} | {fb[n]['speaker']['worst_decile_mean']:.3f} |")
LAB = {"lstm_full": "LSTM", "wavlm_weighted": "WavLM"}


def mlab(c):
    if c.get("n_enrol"):
        return f"Speaker normalisation ({c['n_enrol']} enrolment clips)"
    if c["method"] == "speaker_norm":
        return "Speaker normalisation (all clips)"
    return f"Group DRO ({c['attribute']}{' × class' if 'x_class' in c['variant'] else ''})"


mit_rows = [f"| {LAB[c['base']]} | {mlab(c)} | {','.join(map(str, c['seeds']))} | {c['before']['accuracy']:.3f} → {c['after']['accuracy']:.3f} | "
            f"{c['before']['macro_f1']:.3f} → {c['after']['macro_f1']:.3f} | "
            f"{c['speaker_before']['worst_decile_mean']:.3f} → {c['speaker_after']['worst_decile_mean']:.3f} | "
            f"{c['attributes']['Sex']['acc_gap_before']['value']:.3f} → {c['attributes']['Sex']['acc_gap_after']['value']:.3f} |"
            for c in mi["comparisons"]]

README = f"""# FairVoice – Fair and Interpretable Speech Emotion Recognition

**AI4128 Deep Learning · Option 2 · Academic City University (2026/2027) · Owen Dzeni Tutu (Roll No. 10022300202)**

FairVoice trains and audits speech emotion recognition (SER) models on CREMA-D: a BiLSTM on acoustic features and
classifiers on frozen self-supervised transformer embeddings (WavLM-Base+, wav2vec 2.0 Base). It measures accuracy and
macro-F1 speaker-independently, evaluates performance across demographic groups and individual speakers with
uncertainty estimates, explains what the models rely on, and tests four fairness-mitigation strategies with
before/after comparisons. Everything is reproducible with one command.

## 1. Research objectives and problem statement

Repository: <https://github.com/etornamowen/FairVoice-deep-learning-project>

Build a six-class SER system (anger, disgust, fear, happiness, neutral, sadness) that generalises to unseen speakers, and
answer: (1) does an LSTM on hand-crafted features or a transformer-embedding classifier work better; (2) does performance
differ across sex, age, race, ethnicity and individual speakers, and is any difference evidence of bias; (3) which acoustic
evidence do the models use; (4) can disparities be reduced, and at what cost? Full report:
`reports/FairVoice_Technical_Report.pdf` (Word version alongside).

## 2. Key results (out-of-fold, 91 actors, 5 speaker-independent folds × 3 seeds)

| Model | Accuracy | Macro-F1 | Macro-P | Macro-R | CPU ms/clip |
|---|---|---|---|---|---|
{row("lstm_full", "A: BiLSTM, 127-d acoustic features")}
{row("wavlm_weighted", "B: WavLM-Base+ (frozen, layer-weighted)")}
{row("wav2vec2_weighted", "B′: wav2vec 2.0 Base (frozen, layer-weighted)")}

Human audio-only recognition rate on the same clips (crowd ratings): {S['eda']['human_audio_accuracy']:.3f}.

**Fairness** – accuracy gap (max − min group) with permutation p-value, and per-speaker accuracy:

| Model | Sex | Age group | Race | Ethnicity | Speaker accuracy range | Worst 10% of speakers |
|---|---|---|---|---|---|---|
{chr(10).join(fair_rows)}

**Mitigation** (same folds; LSTM variants seed 0 vs baseline seed 0, WavLM variants 3 seeds):

| Model | Method | Seeds | Accuracy | Macro-F1 | Worst-decile speakers | Sex gap |
|---|---|---|---|---|---|---|
{chr(10).join(mit_rows)}

See `results/experiments.md` for the full experiment registry and `results/summary.json` for every number.

## 3. Dataset

**CREMA-D** (Cao et al., IEEE Trans. Affective Computing, 2014): 7,442 clips, 91 actors (48 male, 43 female, aged 20–74),
12 sentences, 6 emotions, actor-level age/sex/race/ethnicity metadata and crowd-sourced audio-only ratings.
Source: <https://github.com/CheyneyComputerScience/CREMA-D>. Licence: Open Database License (ODbL 1.0), contents under
DbCL 1.0. One silent clip (`1076_MTI_SAD_XX`) is excluded, leaving 7,441. **Not available** in the data and therefore
not evaluated (and never inferred from audio): gender identity, native language/accent, socio-economic status,
disability, and any Ghanaian or African language. Alternative subgroups are evaluated instead: individual speakers,
recording-condition proxies, simulated noise, and classes. See `data/README.md`.

**Acquisition:** `python run_pipeline.py --stages data` downloads the metadata and all WAV files (about 600 MB) from the
official repository via Git LFS media URLs into `data/raw/crema_d/` and builds the manifest and folds.
`python scripts/verify_audio.py --delete` removes truncated WAVs after an interrupted download.

**Splits:** 5-fold cross-validation over *actors*, stratified by sex × race; in each fold, ~15% of the remaining actors form
the validation set (early stopping and model selection) and the rest train. No actor appears in two partitions
(`tests/test_core.py`). Seeds and folds are fixed in `config/config.yaml`.

## 4. Method overview

| Stage | Implementation |
|---|---|
| Preprocessing | mono → 16 kHz → trim silence (−40 dB) → ≤ 6 s → peak-normalise (`src/data/crema_d.py::load_audio`) |
| Model A features | 40 MFCC + Δ + ΔΔ, log-F0 (YIN) + voicing, log-RMS, ZCR, centroid, roll-off, flatness = 127-d @ 10 ms (`src/features/acoustic.py`) |
| Model A | Conv1d(k5,s3) → 2-layer BiLSTM(128) → attention pooling → MLP; dropout 0.4, wd 1e-2, time/feature masking (`src/models/architectures.py`) |
| Model B features | frozen WavLM-Base+ / wav2vec 2.0 Base, all 13 layers mean-pooled → cache [N, 13, 768] (`src/features/embeddings.py`) |
| Model B | softmax layer weights → LayerNorm → MLP 768-256-6 |
| Training | AdamW, early stopping on validation macro-F1, 3 seeds × 5 folds (`src/training/`) |
| Fairness | group metrics, gaps, equal-opportunity (TPR) gap, speaker-cluster bootstrap CIs, speaker permutation tests, clustered logistic regression (`src/fairness/`) |
| Explainability | exact group SHAP (LSTM), frequency-band SHAP (both), Integrated Gradients, time occlusion, layer weights (`src/explainability/`) |
| Mitigation | Group DRO (speakers; sex × class), speaker-level feature normalisation (all clips; 12 enrolment clips) (`src/mitigation/`) |
| Robustness | white noise at 20/10/5 dB SNR (`src/evaluation/robustness.py`) |

## 5. Repository structure

```
FairVoice/
├── run_pipeline.py            single-command pipeline (all stages, cached)
├── config/config.yaml         every setting: data, folds, seeds, models, fairness, XAI, mitigation
├── src/                       data/ features/ models/ training/ evaluation/ fairness/ explainability/ mitigation/ utils/
├── scripts/                   per-stage entry points, LSTM tuning, notebook build/execute, README build, audio check
├── notebooks/FairVoice_Research.ipynb   executed research notebook (loads artefacts, recomputes every metric)
├── tests/test_core.py         unit tests (Shapley maths, masked BiLSTM, reweighing, metrics, speaker leakage)
├── data/                      raw (downloaded) and processed (manifest, folds, caches)
├── checkpoints/<variant>/     fold<k>_seed<s>.pt for every trained model (weights + normalisation stats)
├── results/                   predictions/ (OOF), metrics/ (JSON), tables/ (CSV), experiment_logs/, explainability/,
│                              summary.json, experiments.md / experiments.csv (experiment registry)
├── figures/                   every figure used in the report and notebook
└── reports/                   FairVoice_Technical_Report.docx / .pdf and their generator (build_report.py)
```

## 6. Environment setup

Tested with Python 3.11 on macOS (Apple M4, PyTorch MPS). CUDA or CPU work too (`project.device: auto`).

```bash
cd FairVoice
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
The first run downloads `microsoft/wavlm-base-plus` and `facebook/wav2vec2-base` (about 380 MB each) from the Hugging Face Hub.

## 7. Running

```bash
python run_pipeline.py                     # everything; cached stages are reused
python run_pipeline.py --force             # recompute everything (about 4–5 h on an Apple M4, mostly LSTM training)
python run_pipeline.py --with-report       # also execute the notebook and rebuild the Word/PDF report
python run_pipeline.py --stages fairness explain    # individual stages
```
The notebook and the explainability stage read the cached features and embeddings, so on a fresh machine run
`python run_pipeline.py` once first (it downloads CREMA-D and the encoders, extracts features and embeddings, and reuses
the shipped checkpoints and predictions instead of retraining).

Stages, in order: `data, eda, features, embeddings, train_lstm, train_transformer, evaluate, errors, fairness, explain,
mitigate, robustness, summary`. Convenience wrappers: `scripts/train_lstm.py`, `scripts/train_transformer.py`,
`scripts/evaluate.py`, `scripts/fairness_analysis.py`, `scripts/explainability.py`, `scripts/mitigation.py`.
Other tools: `python scripts/tune_lstm.py` (validation-only hyperparameter selection), `python scripts/execute_notebook.py`,
`python reports/build_report.py`, `python scripts/build_readme.py`, `python -m pytest tests -q`.

## 8. Expected outputs

* `results/predictions/<variant>.csv` – out-of-fold probabilities for every clip, seed and fold.
* `results/metrics/` – `model_metrics.json`, `error_analysis.json`, `fairness_baseline.json`, `explainability.json`,
  `mitigation.json`, `robustness.json`, `eda.json`; consolidated in `results/summary.json`.
* `results/tables/` – model comparison, per-class F1, per-speaker accuracy, fairness groups/disparities, mitigation.
* `figures/` – EDA, training curves, confusion matrices, per-class F1, ablations, error analysis, fairness, XAI,
  robustness and mitigation figures.
* `checkpoints/` – 15 checkpoints per main model, 5 per ablation / LSTM mitigation variant.

## 9. Reproducibility notes

* All randomness is seeded (`project.seeds`, `splits.seed`); re-running a fold reproduces its validation scores exactly
  on the same hardware/backend. MPS/CPU/CUDA kernels can differ in the last digits.
* Hyperparameters of the LSTM were selected on validation folds only (`results/tables/lstm_tuning.csv`).
* The notebook re-runs fold-0 inference from the checkpoints and checks agreement with the saved predictions.

## 10. Known limitations

* Acted, read speech from US-English actors in one studio; results will not transfer directly to spontaneous speech,
  other languages (including Ghanaian languages) or telephone audio.
* Demographic groups are small (7 Asian, 10 Hispanic actors); only gaps of roughly 4–5 points or more are detectable.
* Labels are intended emotions; human listeners recognise only about 40% of clips from audio alone.
* Transformer encoders are frozen (fine-tuning was not computationally feasible across 15 runs on the available hardware).
* LSTM mitigation variants use one seed (compute budget); WavLM variants use three.
* Speaker normalisation needs unlabelled audio from the test speaker; with all clips it is an optimistic upper bound
  because each CREMA-D actor's clips are emotion-balanced.
"""
(ROOT / "README.md").write_text(README)
print("wrote README.md")
