"""Experiment 6: fairness mitigation with before/after comparison under identical folds and seeds.

The mitigation variants (method + grouping) are set in config.yaml (mitigation.variants) after
Experiment 4 identified which disparity to address; the rationale is stored next to them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import summarise
from src.evaluation.reporting import paired_speaker_bootstrap
from src.fairness.groupwise import speaker_table
from src.fairness.report import run_fairness
from src.training.experiments import run_cv
from src.utils.common import get_logger, load_json, path, save_json
from src.utils.plotting import SERIES, TEXT2, plt, save

log = get_logger("mitigation")
BASE = {"lstm_full": ("lstm", "acoustic", {"feature_set": "full"}),
        "wavlm_weighted": ("emb", "wavlm", {"layer_mode": "weighted"})}
LABEL = {"lstm_full": "LSTM", "wavlm_weighted": "WavLM"}
METHOD_LABEL = {"reweigh_kc": "Reweighing", "group_balance": "Group-balanced weights", "groupdro": "Group DRO",
                "speaker_norm": "Speaker norm. (all clips)", "speaker_norm_enrol": "Speaker norm. (12 enrol.)"}


def _mlabel(c):
    if c.get("n_enrol"):
        return METHOD_LABEL["speaker_norm_enrol"]
    if c["method"] == "groupdro":
        return "Group DRO (speakers)" if c.get("attribute") == "speaker" else f"Group DRO ({c.get('attribute')} x class)"
    return METHOD_LABEL[c["method"]]


def _vname(base, v):
    return f"{base}__{v['method']}" + (f"_{v['attribute']}" if v.get("attribute") else "") + \
        ("_x_class" if v.get("with_class") else "") + \
        (f"_enrol{v['n_enrol']}" if v.get("n_enrol") else "")


def run_mitigation(ctx):
    cfg, df = ctx.cfg, ctx.df
    mc = cfg["mitigation"]
    variants = {}
    for base, (kind, key, kw) in BASE.items():
        for v in mc["variants"]:
            name = _vname(base, v)
            mit = {"method": v["method"], "attribute": v.get("attribute"), "with_class": v.get("with_class", False),
                   "n_enrol": v.get("n_enrol")}
            # LSTM variants: seed 0 only (compute budget); compared with the baseline's seed-0 run
            seeds = [0] if kind == "lstm" else None
            run_cv(name, kind, df, ctx.spk, cfg, ctx.inputs(key), force=ctx.force, mitigation=mit, seeds=seeds, **kw)
            variants[name] = (base, v)
    preds = {n: ctx.preds(n) for n in variants}
    # compare like with like: restrict each baseline to the seeds its mitigated variant used
    base_preds = {}
    for n, (b, _) in variants.items():
        bp = ctx.preds(b)
        base_preds[n] = bp[bp.seed.isin(preds[n].seed.unique())]
    fair = run_fairness(ctx, list(variants), {}, tag="mitigation", extra_preds=preds)
    # seed-matched baselines (identical seeds/folds to each mitigated variant)
    uniq = {}
    for n, (b, _) in variants.items():
        key = f"{b}::seeds{'-'.join(map(str, sorted(base_preds[n].seed.unique())))}"
        uniq.setdefault(key, base_preds[n])
    base_fair = run_fairness(ctx, list(uniq), {}, tag="mitigation_baselines", extra_preds=uniq)
    base_key = {n: f"{b}::seeds{'-'.join(map(str, sorted(base_preds[n].seed.unique())))}" for n, (b, _) in variants.items()}
    attrs = cfg["fairness"]["attributes"]
    out = {"variants": mc["variants"], "rationale": mc.get("rationale", ""), "comparisons": [],
           "baseline_seed_variation": {}}
    # reference for regression to the mean: how much the baseline's own worst decile and the seed-0
    # worst speakers move between seeds when nothing is changed
    for b in BASE:
        bp_all = ctx.preds(b)
        per_seed = {int(sd): speaker_table(bp_all[bp_all.seed == sd], df).set_index("speaker") for sd in sorted(bp_all.seed.unique())}
        k0 = max(1, len(per_seed[0]) // 10)
        w0 = per_seed[0].nsmallest(k0, "accuracy").index
        out["baseline_seed_variation"][b] = {
            "worst_decile_by_seed": {sd: float(t.nsmallest(k0, "accuracy").accuracy.mean()) for sd, t in per_seed.items()},
            "seed0_worst_speakers_in_other_seeds": {sd: float(t.loc[w0].accuracy.mean()) for sd, t in per_seed.items()},
            "p90_p10_by_seed": {sd: float(t.accuracy.quantile(0.9) - t.accuracy.quantile(0.1)) for sd, t in per_seed.items()}}
    for name, (base, v) in variants.items():
        bp = base_preds[name]
        sb, sm = summarise(bp), summarise(preds[name])
        st_b, st_m = speaker_table(bp, df), speaker_table(preds[name], df)
        k = max(1, len(st_b) // 10)
        worst_ids = st_b.nsmallest(k, "accuracy").speaker            # baseline's worst decile, tracked after
        rec = {"variant": name, "base": base, "method": v["method"], "attribute": v.get("attribute"), "n_enrol": v.get("n_enrol"),
               "before": {m: sb[m] for m in ["accuracy", "macro_f1", "accuracy_sd", "macro_f1_sd"]},
               "after": {m: sm[m] for m in ["accuracy", "macro_f1", "accuracy_sd", "macro_f1_sd"]},
               "per_class_f1_before": {e: sb["per_class"][e]["f1"] for e in sb["per_class"]},
               "per_class_f1_after": {e: sm["per_class"][e]["f1"] for e in sm["per_class"]},
               "seeds": sorted(int(x) for x in preds[name].seed.unique()),
               "overall_change_ci": paired_speaker_bootstrap(bp, preds[name], df),
               "speaker_before": base_fair["models"][base_key[name]]["speaker"], "speaker_after": fair["models"][name]["speaker"],
               "baseline_worst_decile_before": float(st_b.set_index("speaker").loc[worst_ids].accuracy.mean()),
               "baseline_worst_decile_after": float(st_m.set_index("speaker").loc[worst_ids].accuracy.mean()),
               "speakers_improved": int((st_m.accuracy.to_numpy() > st_b.accuracy.to_numpy()).sum()),
               "speakers_worse": int((st_m.accuracy.to_numpy() < st_b.accuracy.to_numpy()).sum()),
               "attributes": {}}
        for a in attrs + ["Sex_x_Race"]:
            b, m = base_fair["models"][base_key[name]], fair["models"][name]
            rec["attributes"][a] = {
                "groups_before": {g["group"]: g["accuracy"] for g in b["groups"][a]},
                "groups_after": {g["group"]: g["accuracy"] for g in m["groups"][a]},
                **{f"{k_}_{when}": src["disparity"][a][k_]
                   for k_ in ["acc_gap", "f1_gap", "tpr_gap", "worst_acc"] for when, src in [("before", b), ("after", m)]}}
        out["comparisons"].append(rec)
        st_b.merge(st_m[["speaker", "accuracy"]], on="speaker", suffixes=("_before", "_after")).to_csv(
            path("results", "tables", f"mitigation_speakers_{name}.csv"), index=False)
        log.info("%s: acc %.4f -> %.4f | P90-P10 %.3f -> %.3f | worst decile %.3f -> %.3f", name, sb["accuracy"], sm["accuracy"],
                 rec["speaker_before"]["gap_p90_p10"], rec["speaker_after"]["gap_p90_p10"],
                 rec["baseline_worst_decile_before"], rec["baseline_worst_decile_after"])
    save_json(out, path("results", "metrics", "mitigation.json"))
    rows = []
    for c in out["comparisons"]:
        rows.append({"model": LABEL[c["base"]], "method": _mlabel(c),
                     "acc_before": c["before"]["accuracy"], "acc_after": c["after"]["accuracy"],
                     "f1_before": c["before"]["macro_f1"], "f1_after": c["after"]["macro_f1"],
                     "spk_sd_before": c["speaker_before"]["acc_sd"], "spk_sd_after": c["speaker_after"]["acc_sd"],
                     "p90_p10_before": c["speaker_before"]["gap_p90_p10"], "p90_p10_after": c["speaker_after"]["gap_p90_p10"],
                     "worst_decile_before": c["speaker_before"]["worst_decile_mean"], "worst_decile_after": c["speaker_after"]["worst_decile_mean"],
                     **{f"{a}_gap_before": c["attributes"][a]["acc_gap_before"]["value"] for a in attrs},
                     **{f"{a}_gap_after": c["attributes"][a]["acc_gap_after"]["value"] for a in attrs},
                     **{f"{a}_p_after": c["attributes"][a]["acc_gap_after"]["p_perm"] for a in attrs}})
    pd.DataFrame(rows).to_csv(path("results", "tables", "mitigation_before_after.csv"), index=False)
    _plot(out, attrs)
    return out


def _plot(out, attrs):
    comps = out["comparisons"]
    bases = list(dict.fromkeys(c["base"] for c in comps))
    methods = list(dict.fromkeys(_mlabel(c) for c in comps))
    mcol = {"Baseline": "#9c9c9c", **{m: SERIES[k + 1] for k, m in enumerate(methods)}}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={"width_ratios": [2.3, 1.6, 1.3]})
    # (a) per-speaker accuracy distributions, grouped by model
    pos, data, cols = [], [], []
    for bi, base in enumerate(bases):
        cs = [c for c in comps if c["base"] == base]
        s0 = pd.read_csv(path("results", "tables", f"mitigation_speakers_{cs[0]['variant']}.csv"))
        series = [("Baseline", s0.accuracy_before.to_numpy())] + \
                 [(_mlabel(c), pd.read_csv(path("results", "tables", f"mitigation_speakers_{c['variant']}.csv")).accuracy_after.to_numpy()) for c in cs]
        for k, (lab, v) in enumerate(series):
            pos.append(bi * (len(series) + 1) + k); data.append(v); cols.append(mcol[lab])
    bp = axes[0].boxplot(data, positions=pos, patch_artist=True, widths=0.7, medianprops={"color": "#191919"},
                         flierprops={"markersize": 3})
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.85)
    n = len(methods) + 1
    axes[0].set_xticks([bi * (n + 1) + (n - 1) / 2 for bi in range(len(bases))], [LABEL[b] for b in bases])
    axes[0].set_ylabel("Per-speaker accuracy"); axes[0].set_title("(a) Accuracy of individual speakers", fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=mcol[m]) for m in ["Baseline"] + methods]
    fig.legend(handles, ["Baseline"] + methods, fontsize=7.5, loc="upper center", ncol=len(methods) + 1,
               bbox_to_anchor=(0.5, 1.08))
    fig.subplots_adjust(wspace=0.32)
    # (b) trade-off: change in overall accuracy vs change in worst-decile accuracy
    marker = {bases[0]: "o", bases[-1]: "s"}
    for c in comps:
        dx = 100 * (c["after"]["accuracy"] - c["before"]["accuracy"])
        dy = 100 * (c["speaker_after"]["worst_decile_mean"] - c["speaker_before"]["worst_decile_mean"])
        axes[1].scatter(dx, dy, color=mcol[_mlabel(c)], marker=marker[c["base"]], s=55, edgecolor="white", linewidth=1, zorder=3)
    for b in bases:   # baseline seed-to-seed range of the worst decile (what "no change" looks like)
        v = list(out["baseline_seed_variation"][b]["worst_decile_by_seed"].values())
        rng = 100 * (max(v) - min(v))
        axes[1].axhspan(-rng, rng, color="#e6e6e6", zorder=0)
    axes[1].axhline(0, color="#9c9c9c", linewidth=0.8); axes[1].axvline(0, color="#9c9c9c", linewidth=0.8)
    axes[1].set_xlabel("Δ overall accuracy (points)"); axes[1].set_ylabel("Δ worst-10% speaker accuracy (points)")
    axes[1].set_title("(b) Trade-off (o LSTM, ■ WavLM)", fontsize=9)
    axes[1].text(0.02, 0.02, "grey band: baseline\nseed-to-seed range", transform=axes[1].transAxes, fontsize=6.5, color=TEXT2)
    # (c) sex accuracy gap before/after
    w = 0.8 / n
    for bi, base in enumerate(bases):
        cs = [c for c in comps if c["base"] == base]
        vals = [("Baseline", cs[0]["attributes"]["Sex"]["acc_gap_before"]["value"])] + \
               [(_mlabel(c), c["attributes"]["Sex"]["acc_gap_after"]["value"]) for c in cs]
        for k, (lab, v) in enumerate(vals):
            axes[2].bar(bi + (k - (n - 1) / 2) * w, 100 * v, w * 0.9, color=mcol[lab])
    axes[2].set_xticks(range(len(bases)), [LABEL[b] for b in bases])
    axes[2].set_ylabel("Female − male accuracy gap (points)"); axes[2].set_title("(c) Sex gap", fontsize=9)
    save(fig, "mitigation_before_after.png")
