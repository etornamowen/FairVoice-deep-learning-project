"""Consolidated experiment registry: results/experiments.md and results/experiments.csv."""
from __future__ import annotations

import pandas as pd

from src.utils.common import path


def _fmt(m, k):
    return f"{m[k]:.4f} ± {m.get(k + '_sd', 0):.4f}" if m.get("n_seeds", 1) > 1 else f"{m[k]:.4f}"


def write_registry(ctx, s: dict):
    mm = s.get("model_metrics", {}).get("models", {})
    split = "5-fold speaker-independent CV (91 actors; each fold: 18-19 test, 12 validation, 60-61 training speakers)"
    rows = []

    def add(eid, objective, variant, config, metrics, artefacts):
        rows.append({"id": eid, "objective": objective, "variant": variant, "split": split, "config": config,
                     "results": metrics, "artefacts": artefacts})

    lc, tc = ctx.cfg["lstm"], ctx.cfg["transformer"]
    if "lstm_full" in mm:
        m = mm["lstm_full"]
        add("E1", "LSTM acoustic-feature baseline", "lstm_full",
            f"127-d MFCC+Δ+ΔΔ+prosody; BiLSTM {lc['num_layers']}x{lc['hidden_size']}, attentive pooling, dropout {lc['dropout']}; "
            f"AdamW lr {lc['lr']}, wd {lc['weight_decay']}, batch {lc['batch_size']}, ≤{lc['max_epochs']} epochs, patience {lc['patience']}; seeds 0-2",
            f"acc {_fmt(m, 'accuracy')}; macro-F1 {_fmt(m, 'macro_f1')}", "checkpoints/lstm_full, results/predictions/lstm_full.csv")
    for n, lab in [("wavlm_weighted", "WavLM-Base+"), ("wav2vec2_weighted", "wav2vec 2.0 Base")]:
        if n in mm:
            m = mm[n]
            add("E2", f"Transformer-embedding classifier ({lab}, frozen)", n,
                f"13 layers x 768 mean-pooled; softmax layer weights + LayerNorm + MLP(768-{tc['hidden']}-6); AdamW lr {tc['lr']}, "
                f"batch {tc['batch_size']}, ≤{tc['max_epochs']} epochs, patience {tc['patience']}; seeds 0-2",
                f"acc {_fmt(m, 'accuracy')}; macro-F1 {_fmt(m, 'macro_f1')}", f"checkpoints/{n}, results/predictions/{n}.csv")
    pc = s.get("model_metrics", {}).get("paired_comparisons", {})
    if pc:
        add("E3", "Comparative evaluation + error analysis", "all main models", "paired speaker bootstrap (2000)",
            "; ".join(f"{k}: Δacc {v['accuracy']['diff']:+.4f} [{v['accuracy']['ci_low']:+.4f}, {v['accuracy']['ci_high']:+.4f}]" for k, v in pc.items()),
            "results/metrics/model_metrics.json, results/metrics/error_analysis.json")
    fb = s.get("fairness_baseline", {}).get("models", {})
    if fb:
        txt = []
        for n, r in fb.items():
            txt.append(n + ": " + ", ".join(f"{a} gap {d['acc_gap']['value']:.3f} (p={d['acc_gap']['p_perm']:.3f})"
                                            for a, d in r["disparity"].items() if a != "Sex_x_Race"))
        add("E4", "Group-wise fairness evaluation", "all main models", "speaker-cluster bootstrap CIs, speaker-level permutation tests",
            " | ".join(txt), "results/metrics/fairness_baseline.json, results/tables/fairness_*")
    if "explainability" in s:
        e = s["explainability"]
        add("E5", "Explainability (group SHAP, band SHAP, IG, occlusion, layer weights)", "lstm_full, wavlm_weighted",
            "exact Shapley over 7 feature groups / 5 frequency bands; out-of-fold models, seed 0",
            f"KernelSHAP check max |diff| {max(c['max_abs_diff'] for c in e['kernel_shap_check']):.2e}; "
            f"temporal agreement median rho {e['temporal_agreement']['median_rho']:.2f}",
            "results/metrics/explainability.json, results/explainability/")
    if "mitigation" in s:
        mi = s["mitigation"]
        add("E6", "Fairness mitigation (speaker-level disparity)", ", ".join(c["variant"] for c in mi["comparisons"]),
            f"variants {mi['variants']}; same folds and seeds as baseline",
            "; ".join(f"{c['variant']}: acc {c['before']['accuracy']:.4f}->{c['after']['accuracy']:.4f}, worst-decile speakers "
                      f"{c['speaker_before']['worst_decile_mean']:.3f}->{c['speaker_after']['worst_decile_mean']:.3f}, sex gap "
                      f"{c['attributes']['Sex']['acc_gap_before']['value']:.3f}->{c['attributes']['Sex']['acc_gap_after']['value']:.3f}"
                      for c in mi["comparisons"]), "results/metrics/mitigation.json, results/tables/mitigation_*")
    for n, m in mm.items():
        if n in ("lstm_full", "wavlm_weighted", "wav2vec2_weighted"):
            continue
        add("A", "Ablation", n, "seed 0 only; otherwise identical to the main configuration",
            f"acc {m['accuracy']:.4f}; macro-F1 {m['macro_f1']:.4f}", f"results/predictions/{n}.csv")
    if "robustness" in s:
        r = s["robustness"]["models"]
        add("E7", "Recording-condition robustness (white noise)", "lstm_full, wavlm_weighted (seed 0)", "SNR 20/10/5 dB",
            "; ".join(f"{k}: " + ", ".join(f"{c} F1 {v['macro_f1']:.3f}" for c, v in r[k].items()) for k in r),
            "results/metrics/robustness.json")
    t = pd.DataFrame(rows)
    t.to_csv(path("results", "experiments.csv"), index=False)
    with open(path("results", "experiments.md"), "w") as f:
        f.write("# FairVoice experiment registry\n\nGenerated by `run_pipeline.py --stages summary` from saved results.\n\n")
        for r in rows:
            f.write(f"## {r['id']} - {r['objective']}\n\n- **Variant:** {r['variant']}\n- **Split:** {r['split']}\n"
                    f"- **Configuration:** {r['config']}\n- **Results:** {r['results']}\n- **Artefacts:** {r['artefacts']}\n\n")
