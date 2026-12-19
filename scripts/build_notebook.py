#!/usr/bin/env python
"""Generate notebooks/FairVoice_Research.ipynb (executed afterwards by execute_notebook.py).

Every number printed by the notebook is computed in the notebook from saved predictions,
checkpoints and caches produced by run_pipeline.py; set RETRAIN = True to retrain instead.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# FairVoice – Fair and Interpretable Speech Emotion Recognition

**AI4128 Deep Learning · Option 2 · Academic City University · Owen Dzeni Tutu (Roll No. 10022300202)**

This notebook walks through the complete FairVoice study: dataset, exploratory analysis, preprocessing and features,
an LSTM on acoustic features (Model A), a classifier on frozen self-supervised transformer embeddings (Model B),
evaluation and error analysis, group-wise fairness evaluation, explainability, and fairness mitigation with a
before/after comparison.

**How it runs.** The heavy computation (feature/embedding extraction and 5-fold × 3-seed training) is done by
`python run_pipeline.py`, which caches every artefact. This notebook loads those artefacts and *recomputes* every
metric it shows; it also re-runs inference from saved checkpoints to prove they reproduce the saved predictions.
Set `RETRAIN = True` in the next cell to retrain models from inside the notebook instead (about 2 hours on an Apple M4).
""")
code("""
import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
from IPython.display import Image, display, Markdown
from src.utils.common import load_config, path, EMOTIONS, EMOTION_NAMES, load_json
from src.pipeline import Ctx, MAIN, ABLATIONS, DISPLAY
pd.set_option("display.precision", 4); pd.set_option("display.width", 160)
RETRAIN = False
cfg = load_config()
ctx = Ctx(cfg, force=RETRAIN)
print("project root:", ROOT)
print("torch", torch.__version__, "| device:", "mps" if torch.backends.mps.is_available() else "cpu")
""")
md("""
## 1. Research objectives

1. Build a speech emotion recogniser for six categories (anger, disgust, fear, happiness, neutral, sadness) and evaluate it speaker-independently.
2. Compare a recurrent model on hand-crafted acoustic features (LSTM) with a classifier on pretrained transformer speech representations (WavLM / wav2vec 2.0).
3. Measure whether performance differs across speaker groups (sex, age, race, ethnicity) and across non-demographic subgroups (individual speakers, recording conditions, classes), with uncertainty estimates.
4. Explain what the models rely on (acoustic feature groups, frequency bands, time regions, encoder layers).
5. Test at least one fairness-mitigation method and report before/after results honestly.
""")
md("""
## 2. Dataset: CREMA-D

CREMA-D (Cao et al., 2014) contains 7,442 audio-visual clips of **91 professional actors** (48 male, 43 female, aged 20–74)
reading **12 fixed sentences** in **six emotions**; one sentence was also recorded at three intensity levels. It was
chosen because it is the only widely used open SER corpus with **per-speaker demographic metadata** (age, sex, race,
ethnicity) and enough speakers for speaker-independent cross-validation; it also ships **crowd-sourced perceptual ratings**
(about 9 audio-only ratings per clip), which provide a human reference. Licence: Open Database License (ODbL 1.0).

The manifest below is built by `src/data/crema_d.py` from the official files; nothing demographic is inferred from audio.
""")
code("""
df, spk = ctx.df, ctx.spk
split = load_json(path("data", "processed", "split_report.json"))
print(f"clips listed: {split['n_clips_listed']}, used: {split['n_clips_used']}, excluded: {split['n_excluded']}")
print("excluded:", [(e['file'], e['exclude_reason']) for e in split['excluded']])
df[["file", "speaker", "sentence", "emotion", "intensity", "Sex", "Age", "AgeGroup", "Race", "Ethnicity", "duration", "human_correct", "fold"]].head(8)
""")
md("""
### Speaker-independent splitting

Each of the 91 actors is assigned to exactly one of five test folds (stratified by sex × race). Within every fold, ~15% of the
remaining actors form the validation set used for early stopping, and the rest train the model. Every model variant uses the
same folds and seeds, so all 91 actors receive out-of-fold test predictions. The check below verifies there is no speaker leakage.
""")
code("""
from src.data.crema_d import fold_indices
rows = []
for f in range(cfg["splits"]["n_folds"]):
    idx = fold_indices(df, spk, f)
    s = {k: set(df.speaker.iloc[v]) for k, v in idx.items()}
    assert not (s["train"] & s["val"]) and not (s["train"] & s["test"]) and not (s["val"] & s["test"])
    rows.append({"fold": f, **{f"{k}_speakers": len(v) for k, v in s.items()}, **{f"{k}_clips": len(v) for k, v in idx.items()}})
print("no speaker appears in two partitions of any fold")
pd.DataFrame(rows)
""")
md("## 3. Exploratory data analysis")
code("""
eda = load_json(path("results", "metrics", "eda.json"))
print("clips per emotion:", eda["emotion_counts"], "| imbalance ratio (max/min):", round(eda["imbalance_ratio"], 3))
print("speakers by sex:", eda["speakers_by"]["Sex"]); print("speakers by race:", eda["speakers_by"]["Race"])
print("speakers by age group:", eda["speakers_by"]["AgeGroup"]); print("speakers by ethnicity:", eda["speakers_by"]["Ethnicity"])
print(f"duration: mean {eda['duration']['mean']:.2f}s, min {eda['duration']['min']:.2f}s, max {eda['duration']['max']:.2f}s")
print(f"human audio-only recognition rate: {eda['human_audio_accuracy']:.3f}")
print("median F0 by sex (Hz):", {k: round(v, 1) for k, v in eda["mean_f0_by_sex"].items()})
for f in ["eda_emotion_distribution", "eda_demographics", "eda_speakers_durations", "eda_human_recognition"]:
    display(Image(str(path("figures", f + ".png")), width=900))
""")
md("""
**Observations.** Classes are nearly balanced (Neutral has 1,087 clips vs 1,270–1,271 for the others, because the neutral
condition has no intensity variants). Demographic groups are **not** balanced: 61 Caucasian vs 22 African-American, 7 Asian and 1 actor of
unknown race; only 10 Hispanic actors. Small groups make group-level estimates uncertain, so all fairness numbers below carry
speaker-bootstrap confidence intervals, and groups with fewer than five actors are excluded from gap statistics. Human listeners
recognise only about 40% of clips from audio alone, a reminder that acted emotion in a single sentence is intrinsically ambiguous.
""")
md("## 4. Audio preprocessing and feature extraction")
code("""
from src.data.crema_d import load_audio
from src.features.acoustic import extract_from_wave, FEATURE_GROUPS, FEATURE_NAMES
r = df[(df.speaker == 1001) & (df.file.str.contains("IEO_ANG_HI"))].iloc[0]
y = load_audio(path(r.path), cfg)
full, logmel = extract_from_wave(y, cfg)
print(f"{r.file}: {len(y)/16000:.2f}s after trimming; features {full.shape} (frames x dims), log-mel {logmel.shape}")
print({g: f"cols {s.start}-{s.stop-1}" for g, s in FEATURE_GROUPS.items()})
display(Image(str(path("figures", "eda_signal_examples.png")), width=950))
display(Image(str(path("figures", "eda_prosody_by_emotion_sex.png")), width=800))
""")
md("""
Preprocessing (identical for both models): read WAV → average channels to mono → resample to 16 kHz if needed → trim
leading/trailing silence (40 dB below peak) → truncate to 6 s → peak-normalise to 0.95. The LSTM receives 127 frame-level
features every 10 ms (40 MFCC, 40 Δ, 40 ΔΔ, log-F0 and voicing, log-RMS energy, ZCR, spectral centroid, roll-off and flatness),
standardised with statistics from the training fold only. The second figure shows why sex matters for fairness:
female voices have a much higher F0, so pitch-based cues are distributed differently across groups.
""")
md("## 5. Model A – LSTM on acoustic features")
code("""
from src.models.architectures import LSTMClassifier, EmbeddingClassifier, count_params
lc = cfg["lstm"]
m = LSTMClassifier(127, 6, lc["hidden_size"], lc["num_layers"], lc["bidirectional"], lc["dropout"])
print(m); print("trainable parameters:", count_params(m))
""")
code("""
from src.training.experiments import run_cv
if RETRAIN:
    for n in ["lstm_full"]:
        kind, key, kw = MAIN[n]; run_cv(n, kind, df, spk, cfg, ctx.inputs(key), force=True, **kw)
hist = pd.read_csv(path("results", "experiment_logs", "lstm_full_history.csv"))
print(hist.groupby(["seed", "fold"]).agg(epochs=("epoch", "max"), best_val_f1=("val_f1", "max")).reset_index().pivot(index="seed", columns="fold", values="best_val_f1"))
""")
md("## 6. Model B – classifier on frozen transformer embeddings")
md("""
Each preprocessed waveform is passed once through a frozen pretrained encoder (WavLM-Base+, and wav2vec 2.0 Base for
comparison). The hidden states of all 13 layers (CNN feature projection + 12 transformer blocks) are mean-pooled over time and cached
(`[N, 13, 768]`). The classifier learns a softmax weighting over layers, followed by LayerNorm and an MLP (768→256→6).
Freezing keeps training cheap (seconds per fold) and avoids overfitting 94M parameters to ~60 training actors; the cost is that the
representation is not adapted to emotion (fine-tuning is discussed as future work).
""")
code("""
E = ctx.emb("wavlm")
print("WavLM embedding cache:", E.shape, E.dtype)
tc = cfg["transformer"]
mb = EmbeddingClassifier(E.shape[1], E.shape[2], 6, tc["hidden"], tc["dropout"])
print(mb); print("trainable parameters:", count_params(mb))
if RETRAIN:
    for n in ["wavlm_weighted", "wav2vec2_weighted"]:
        kind, key, kw = MAIN[n]; run_cv(n, kind, df, spk, cfg, ctx.inputs(key), force=True, **kw)
""")
md("""
### Reproducibility check: re-run fold-0 inference from the saved checkpoints

The cell below reloads the seed-0, fold-0 checkpoints of both models, predicts the fold-0 test speakers from the cached inputs,
and compares the result with the saved out-of-fold predictions.
""")
code("""
from src.training.experiments import load_model, lstm_input
idx = fold_indices(df, spk, 0)["test"]
m, st = load_model(path("checkpoints", "lstm_full", "fold0_seed0.pt"))
feats = ctx.feats["full"]
xs = [lstm_input(feats[i], st) for i in idx]
preds_l = []
with torch.no_grad():
    for b in range(0, len(xs), 256):
        chunk = xs[b:b+256]; T = max(len(x) for x in chunk)
        X = torch.zeros(len(chunk), T, chunk[0].shape[1])
        for k, x in enumerate(chunk): X[k, :len(x)] = torch.from_numpy(x)
        preds_l.append(m(X, torch.tensor([len(x) for x in chunk])).argmax(-1).numpy())
preds_l = np.concatenate(preds_l)
saved = pd.read_csv(path("results", "predictions", "lstm_full.csv")).query("seed == 0 and fold == 0").set_index("file").loc[df.file.iloc[idx]]
print(f"LSTM fold-0 agreement with saved predictions: {(preds_l == saved.pred.to_numpy()).mean():.4f}")
mt, _ = load_model(path("checkpoints", "wavlm_weighted", "fold0_seed0.pt"))
with torch.no_grad():
    pt = mt(torch.from_numpy(E[idx])).argmax(-1).numpy()
saved_t = pd.read_csv(path("results", "predictions", "wavlm_weighted.csv")).query("seed == 0 and fold == 0").set_index("file").loc[df.file.iloc[idx]]
print(f"WavLM fold-0 agreement with saved predictions: {(pt == saved_t.pred.to_numpy()).mean():.4f}")
""")
md("## 7. Model comparison and performance evaluation")
code("""
from src.evaluation.metrics import summarise, confusion
names = [n for n in MAIN if path("results", "predictions", f"{n}.csv").exists()]
rows = []
for n in names:
    s = summarise(ctx.preds(n))
    rows.append({"model": DISPLAY[n], "accuracy": s["accuracy"], "acc_sd(seeds)": s["accuracy_sd"], "macro_F1": s["macro_f1"],
                 "F1_sd(seeds)": s["macro_f1_sd"], "macro_precision": s["macro_precision"], "macro_recall": s["macro_recall"],
                 "weighted_F1": s["weighted_f1"], "acc_sd(folds)": s["accuracy_fold_sd"]})
comp = pd.DataFrame(rows); display(comp)
mm = load_json(path("results", "metrics", "model_metrics.json"))
for k, v in mm["paired_comparisons"].items():
    print(f"{k}: delta accuracy {v['accuracy']['diff']:+.4f} (95% CI {v['accuracy']['ci_low']:+.4f}..{v['accuracy']['ci_high']:+.4f}), "
          f"delta macro-F1 {v['macro_f1']['diff']:+.4f} (95% CI {v['macro_f1']['ci_low']:+.4f}..{v['macro_f1']['ci_high']:+.4f})")
eff = pd.DataFrame({DISPLAY[n]: {"trainable params": mm["models"][n]["trainable_params"],
                                 "params at inference": mm["models"][n]["efficiency"]["total_params_inference"],
                                 "CPU latency per clip (ms)": round(mm["models"][n]["efficiency"]["latency_ms_median"], 1),
                                 "training time, 15 runs (min)": round(mm["models"][n]["train_seconds_total"] / 60, 1)} for n in names}).T
display(eff)
""")
code("""
pc = pd.DataFrame({DISPLAY[n]: summarise(ctx.preds(n))["per_class"] for n in names})
display(pd.DataFrame({m: {e: pc.loc[e, m]["f1"] for e in EMOTIONS} for m in pc.columns}).rename(index=EMOTION_NAMES).style.format("{:.3f}").set_caption("Per-class F1"))
for f in ["training_curves", "confusion_matrices", "per_class_f1", "model_and_ablation_comparison"]:
    display(Image(str(path("figures", f + ".png")), width=950))
""")
md("### Ablations (seed 0, same folds)")
md("""
**Interpretation.** The frozen WavLM classifier beats the LSTM by about 14 accuracy points (paired speaker-bootstrap CI above),
and wav2vec 2.0 sits between them. Seed variation is tiny compared with fold variation: which actors are tested matters more
than initialisation. The LSTM's validation loss rises after a few epochs while its training F1 keeps climbing, i.e. it over-fits
to its ~61 training actors; the embedding heads generalise better because most of the representation was learned from large
unlabelled corpora. Anger and neutral are easiest; fear, disgust and sadness are hardest for every model.
""")
code("""
tab = pd.read_csv(path("results", "tables", "model_comparison.csv"))
display(tab[["variant", "accuracy", "macro_f1", "macro_precision", "macro_recall", "seeds", "params", "epochs"]].sort_values("macro_f1", ascending=False))
""")
md("""
The four LSTM input representations are within about 1.5 macro-F1 points of each other, so the recurrent model is limited by
cross-speaker generalisation rather than by its features. For the transformers, pooling matters: the last layer alone loses about
6 (WavLM) and 14 (wav2vec 2.0) macro-F1 points relative to the learned layer weighting.
""")
md("## 8. Error analysis")
code("""
ea = load_json(path("results", "metrics", "error_analysis.json"))
for n in names:
    e = ea[n]
    print(f"--- {DISPLAY[n]}: {e['n_errors']} errors (seed-averaged predictions)")
    print("  top confusions:", ", ".join(f"{c['true']}->{c['pred']} {c['share_of_errors']:.1%}" for c in e["top_confusions"][:5]))
    print("  accuracy by intensity:", {k: round(v["accuracy"], 3) for k, v in e["by_intensity"].items()})
    print(f"  accuracy when most listeners were right / wrong: {e['acc_when_humans_right']:.3f} / {e['acc_when_humans_wrong']:.3f}")
    print(f"  model errors that match the listeners' plurality vote: {e['errors_matching_crowd_vote']:.1%}")
    print(f"  per-speaker accuracy: min {e['speaker_acc']['min']:.3f}, median {e['speaker_acc']['median']:.3f}, max {e['speaker_acc']['max']:.3f};"
          f" Spearman with human per-speaker accuracy {e['speaker_acc']['spearman_vs_human']:.2f} (p={e['speaker_acc']['spearman_p']:.1e})")
print("error overlap LSTM vs WavLM:", {k: round(v, 3) for k, v in ea["overlap_lstm_wavlm"].items()})
display(pd.DataFrame(ea["wavlm_weighted"]["high_confidence_errors"])[["file", "true", "pred", "conf", "voice_vote", "human_correct", "Sex", "intensity"]])
for f in ["error_conditions", "speaker_model_vs_human"]:
    display(Image(str(path("figures", f + ".png")), width=950))
""")
md("""
**Interpretation.** Errors concentrate among fear, disgust, sadness and neutral. Accuracy rises steeply with the share of human
listeners who recognised a clip, model confidence tracks human agreement, and about a quarter of errors coincide with the
listeners' plurality vote - many "errors" are ambiguous portrayals. Per-speaker accuracy varies enormously and correlates with
how recognisable each actor is to humans (rho ~0.5).
""")
md("## 9. Group-wise fairness evaluation")
md("""
**Available attributes:** sex (binary, as recorded), age (binned 20–29, 30–39, 40–49, 50+), race (African American, Asian,
Caucasian, Unknown), ethnicity (Hispanic / not Hispanic). **Not available:** gender identity, native language or accent,
socio-economic status, disability or speech pathology, and any Ghanaian or other African language (all speech is US English).
These are not inferred. Non-demographic subgroups are also evaluated: individual speakers, a recording-quality proxy, classes,
and simulated noise conditions.

Statistics are computed on out-of-fold predictions pooled over three seeds. The **speaker** is the statistical unit: 95% CIs
come from a speaker-cluster bootstrap (2,000 resamples) and p-values from permuting the attribute across speakers (2,000 permutations).
The cell below recomputes the sex analysis from the raw predictions and checks it against the saved results.
""")
code("""
from src.fairness.groupwise import group_analysis
fb = load_json(path("results", "metrics", "fairness_baseline.json"))
ga = group_analysis(ctx.preds("wavlm_weighted"), df, "Sex", n_boot=2000, n_perm=2000)
print("recomputed WavLM sex accuracy gap:", round(ga["disparity"]["acc_gap"]["value"], 4), "| saved:",
      round(fb["models"]["wavlm_weighted"]["disparity"]["Sex"]["acc_gap"]["value"], 4))
rows = []
for n in names:
    for a, d in fb["models"][n]["disparity"].items():
        rows.append({"model": DISPLAY[n], "attribute": a, "groups compared": ", ".join(fb["models"][n].get("compared_groups", {}).get(a, [])) if a != "Sex_x_Race" else "cells >= 4 actors",
                     "acc gap": d["acc_gap"]["value"], "95% CI": f"[{d['acc_gap']['ci_low']:.3f}, {d['acc_gap']['ci_high']:.3f}]",
                     "p (perm.)": d["acc_gap"]["p_perm"], "macro-F1 gap": d["f1_gap"]["value"], "mean TPR gap": d["tpr_gap"]["value"],
                     "worst-group acc": d["worst_acc"]["value"]})
display(pd.DataFrame(rows))
""")
code("""
g = pd.read_csv(path("results", "tables", "fairness_groups_baseline_wavlm_weighted.csv"))
display(g[["attribute", "group", "n_speakers", "n_clips", "accuracy", "acc_ci_low", "acc_ci_high", "macro_f1"]])
display(Image(str(path("figures", "fairness_groups.png")), width=950))
for n in names:
    r = fb["models"][n]
    print(f"{DISPLAY[n]}: speaker accuracy range {r['speaker']['acc_min']:.3f}-{r['speaker']['acc_max']:.3f} (P90-P10 gap {r['speaker']['gap_p90_p10']:.3f});"
          f" recording-proxy tertiles {({k: round(v, 3) for k, v in r['recording_proxy'].items()})}; per-class recall gap {r['class_imbalance']['recall_gap']:.3f}")
""")
md("""
**Interpretation.** All demographic gaps are at most ~5 points. Only the LSTM's female-male gap (4.4 points) has p < 0.05, and it
does not survive a Holm correction over the four attributes. The regression below shows it vanishes once the actor's human
recognition rate is controlled for, and listeners also recognised female actors more often - an observed disparity, not evidence
of model bias. The dominant disparity is between individual speakers (P90-P10 range 26-30 points).
""")
md("### Do demographics or expressiveness explain the differences? (speaker-clustered logistic regression)")
code("""
for n in names:
    reg = fb["models"][n].get("regression", {})
    for label, r in reg.items():
        t = pd.DataFrame(r["terms"])[["term", "odds_ratio", "p"]]
        print(f"{DISPLAY[n]} – {label} (pseudo-R2 {r['pseudo_r2']:.3f})")
        display(t)
""")
md("## 10. Robustness to recording conditions (simulated noise)")
code("""
rb = load_json(path("results", "metrics", "robustness.json"))
display(pd.DataFrame({(m, c): {"macro-F1": v["macro_f1"], "accuracy": v["accuracy"], "sex gap": v["sex_gap"], "age gap": v["age_gap"]}
                      for m, d in rb["models"].items() for c, v in d.items()}).T)
display(Image(str(path("figures", "robustness_noise.png")), width=850))
""")
md("""
**Interpretation.** Recording conditions are the largest risk: at 20 dB SNR the LSTM drops to near chance and WavLM loses ~30
macro-F1 points, and both collapse towards a single negative emotion (disgust / sadness). Sex gaps do not widen under noise.
""")
md("## 11. Explainability")
md("""
Four complementary methods, each applied with the *out-of-fold* model (the one that never saw the explained speaker):

* **Exact group Shapley values (SHAP) for the LSTM** over seven acoustic feature groups; an absent group is replaced by its
  training mean. All 2⁷ = 128 coalitions are evaluated, so values are exact; they are checked against `shap.KernelExplainer`.
* **Frequency-band Shapley values for both models**: the waveform is split into five bands (0–300, 300–1k, 1–2k, 2–4k, 4–8k Hz)
  and absent bands are removed in the FFT domain; this asks the same question of both architectures.
* **Integrated Gradients** (LSTM, time × feature) and **time occlusion** (both models) for individual clips.
* **Learned layer weights** of the transformer head (descriptive; weights are not causal importance).
""")
code("""
from src.explainability.xai import kernel_shap_check, GROUP_NAMES
xr = load_json(path("results", "metrics", "explainability.json"))
chk = kernel_shap_check("lstm_full", df, ctx.feats["full"], xr["kernel_shap_check"][0]["file"])
print("live exact-vs-KernelSHAP check:", chk["file"], "max |diff| =", f"{chk['max_abs_diff']:.2e}",
      "| efficiency: sum(phi) =", round(chk["efficiency_sum"], 4), "= f(all) - f(none) =", round(chk["f_full_minus_f_empty"], 4))
print("mean |phi| per feature group (LSTM):"); display(pd.Series(xr["group_shap"]["mean_abs_phi_pred"]).sort_values(ascending=False).to_frame("mean |phi|"))
display(Image(str(path("figures", "xai_lstm_group_shap.png")), width=950))
""")
code("""
display(pd.DataFrame({k: v["mean_phi_pred"] for k, v in xr["band_shap"].items()}).style.format("{:+.3f}").set_caption("Mean band Shapley value (predicted class)"))
display(Image(str(path("figures", "xai_band_shap.png")), width=950))
display(Image(str(path("figures", "xai_layer_weights.png")), width=650))
display(Image(str(path("figures", "xai_individual_examples.png")), width=1000))
print("temporal agreement LSTM vs WavLM (Spearman of occlusion profiles):", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in xr["temporal_agreement"].items()})
display(pd.DataFrame(xr["examples"])[["file", "description", "true", "lstm_pred", "lstm_conf", "wavlm_pred", "wavlm_conf", "occlusion_spearman"]])
""")
md("""
**Interpretation.** The LSTM relies most on the spectral envelope (MFCC 1-13) and its dynamics; per dimension, pitch and energy are
the most informative, with energy supporting anger and pitch / spectral shape supporting sadness. Its attributions are almost
identical for female and male speakers. In frequency, the LSTM leans on the 0-300 Hz pitch band whereas WavLM uses the 300-2000 Hz
formant region and nearly ignores 0-300 Hz. Both encoders weight middle layers (5-7) most. Occlusion shows the LSTM's decisions
often hinge on one 200 ms window (63% of clips vs 38% for WavLM). Caveat: perturbation methods evaluate the model on modified,
partly off-distribution inputs and do not establish causal reliance.
""")
md("## 12. Fairness mitigation and before/after comparison")
code("""
mi = load_json(path("results", "metrics", "mitigation.json"))
print("variants:", mi["variants"]); print("rationale:", mi["rationale"])
display(pd.read_csv(path("results", "tables", "mitigation_before_after.csv")))
for c in mi["comparisons"]:
    d = c["overall_change_ci"]["accuracy"]
    print(f"{c['variant']}: overall accuracy change {d['diff']:+.4f} (95% CI {d['ci_low']:+.4f}..{d['ci_high']:+.4f}); "
          f"worst speaker decile {c['speaker_before']['worst_decile_mean']:.3f} -> {c['speaker_after']['worst_decile_mean']:.3f}; "
          f"baseline's worst 10% of speakers {c['baseline_worst_decile_before']:.3f} -> {c['baseline_worst_decile_after']:.3f}; "
          f"speakers improved/worse {c['speakers_improved']}/{c['speakers_worse']}")
display(Image(str(path("figures", "mitigation_before_after.png")), width=950))
""")
md("""
**Interpretation.** Group DRO over speakers cost ~2 accuracy points without improving the worst-served speakers. Group DRO over
sex x emotion reduced the (already small) sex gap at no accuracy cost. Speaker-level feature normalisation improved both overall
accuracy and the worst 10% of speakers far beyond seed-to-seed variation - even when estimated from only 12 unlabelled enrolment
clips - at the practical cost of needing enrolment audio per user.
""")
md("## 13. Final findings")
code("""
s = load_json(path("results", "summary.json"))
mmm = s["model_metrics"]["models"]
best = max(names, key=lambda n: mmm[n]["macro_f1"])
print(f"Best model: {DISPLAY[best]} (macro-F1 {mmm[best]['macro_f1']:.3f} ± {mmm[best]['macro_f1_sd']:.3f}; LSTM {mmm['lstm_full']['macro_f1']:.3f}).")
print(f"Human audio-only recognition rate on the same clips: {s['eda']['human_audio_accuracy']:.3f}.")
for n in names:
    d = s["fairness_baseline"]["models"][n]["disparity"]
    sig = [a for a in d if a != "Sex_x_Race" and d[a]["acc_gap"]["p_perm"] < 0.05]
    print(f"{DISPLAY[n]}: attributes with an accuracy gap at p<0.05 (uncorrected for multiple testing): {sig or 'none'}")
print(open(path("results", "experiments.md")).read()[:3000])
""")
md("""
See `reports/FairVoice_Technical_Report.pdf` for the full discussion. The main conclusions are summarised there and in the README;
every number in the report is generated from the same `results/` files that this notebook reads.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "fairvoice", "display_name": "FairVoice (Python 3.11)", "language": "python"},
                                                 "language_info": {"name": "python"}})
out = ROOT / "notebooks" / "FairVoice_Research.ipynb"
nbf.write(nb, out)
print("wrote", out)
