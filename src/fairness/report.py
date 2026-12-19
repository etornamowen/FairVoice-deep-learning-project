"""Experiment 4: group-wise fairness evaluation of every main model."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.fairness.groupwise import group_analysis, speaker_table
from src.utils.common import EMOTIONS, get_logger, path, save_json
from src.utils.plotting import MODEL_COLORS, TEXT2, plt, save

log = get_logger("fairness")


def clipwise_regression(preds: pd.DataFrame, df: pd.DataFrame) -> dict:
    """Logistic regression of per-clip correctness on demographic attributes, with
    speaker-clustered standard errors. Model 2 adds the speaker's crowd (human) recognition
    rate: if demographic coefficients shrink, disparities are explained by how recognisable the
    actor's portrayals are, not by group membership itself."""
    import statsmodels.formula.api as smf
    m = preds.groupby("file").apply(lambda g: (g.pred == g.y).mean(), include_groups=False).rename("acc").reset_index()
    m = m.merge(df, on="file")
    m["correct"] = (m.acc >= 0.5).astype(int)
    spk_h = df.groupby("speaker").human_correct.mean()
    m["speaker_human_acc"] = (m.speaker.map(spk_h) - spk_h.mean()) / spk_h.std()
    m = m[m.Race != "Unknown"]          # single actor with unknown race cannot be estimated
    m["Race"] = pd.Categorical(m.Race, categories=["Caucasian", "African American", "Asian"])
    m["AgeGroup"] = pd.Categorical(m.AgeGroup, categories=sorted(m.AgeGroup.unique()))
    out = {}
    for label, f in [("demographics", "correct ~ C(Sex) + C(AgeGroup) + C(Race) + C(Ethnicity) + C(emotion)"),
                     ("demographics+expressiveness", "correct ~ C(Sex) + C(AgeGroup) + C(Race) + C(Ethnicity) + C(emotion) + speaker_human_acc")]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.logit(f, data=m).fit(disp=0, cov_type="cluster", cov_kwds={"groups": m.speaker})
        tab = pd.DataFrame({"coef": fit.params, "se": fit.bse, "p": fit.pvalues,
                            "odds_ratio": np.exp(fit.params)})
        tab = tab[~tab.index.str.contains("emotion|Intercept")]
        out[label] = {"terms": tab.reset_index().rename(columns={"index": "term"}).to_dict("records"),
                      "pseudo_r2": float(fit.prsquared), "n": int(fit.nobs)}
    return out


def run_fairness(ctx, names: list[str], display: dict, tag: str = "baseline", extra_preds: dict | None = None) -> dict:
    df, cfg = ctx.df, ctx.cfg
    attrs = cfg["fairness"]["attributes"]
    fc = cfg["fairness"]
    res = {"attributes_available": attrs,
           "attributes_unavailable": ["native language / accent (not recorded)", "socio-economic status",
                                      "self-identified gender (only binary 'Sex' recorded)", "disability / speech impairment",
                                      "Ghanaian or other African languages (all speech is US English)"],
           "models": {}}
    df = df.copy()
    df["Sex_x_Race"] = df.Sex + " | " + df.Race
    spk_counts = df.groupby("speaker").first().Sex_x_Race.value_counts()
    preds_all = extra_preds or {n: ctx.preds(n) for n in names}
    for name, preds in preds_all.items():
        r = {"groups": {}, "disparity": {}}
        for a in attrs:
            ga = group_analysis(preds, df, a, n_boot=fc["n_bootstrap"], n_perm=fc["n_permutations"])
            r["groups"][a] = ga["groups"]
            r["disparity"][a] = ga["disparity"]
            r.setdefault("compared_groups", {})[a] = ga["compared_groups"]
        # intersectional (only cells with >= 4 speakers are meaningful)
        ok = spk_counts[spk_counts >= 4].index
        sub_files = df[df.Sex_x_Race.isin(ok)].file
        ga = group_analysis(preds[preds.file.isin(sub_files)], df[df.file.isin(sub_files)], "Sex_x_Race",
                            n_boot=fc["n_bootstrap"] // 2, n_perm=fc["n_permutations"] // 2)
        r["groups"]["Sex_x_Race"] = ga["groups"]; r["disparity"]["Sex_x_Race"] = ga["disparity"]
        st = speaker_table(preds, df)
        r["speaker"] = {"acc_min": float(st.accuracy.min()), "acc_max": float(st.accuracy.max()),
                        "acc_sd": float(st.accuracy.std()), "acc_p10": float(st.accuracy.quantile(0.1)),
                        "acc_p90": float(st.accuracy.quantile(0.9)), "gap_p90_p10": float(st.accuracy.quantile(0.9) - st.accuracy.quantile(0.1)),
                        "worst_decile_mean": float(st.nsmallest(max(1, len(st) // 10), "accuracy").accuracy.mean())}
        # recording-condition proxy (speech-to-floor energy ratio tertiles, clip level)
        m = preds.merge(df[["file", "snr_proxy_db"]], on="file")
        m["snr_t"] = pd.qcut(m.snr_proxy_db, 3, labels=["low", "mid", "high"])
        r["recording_proxy"] = {str(k): float((g.pred == g.y).mean()) for k, g in m.groupby("snr_t", observed=True)}
        # class imbalance: per-class recall vs class share
        share = df.emotion.value_counts(normalize=True).reindex(EMOTIONS)
        rec = {e: float((preds[preds.y == i].pred == i).mean()) for i, e in enumerate(EMOTIONS)}
        r["class_imbalance"] = {"share": share.to_dict(), "recall": rec,
                                "recall_gap": max(rec.values()) - min(rec.values())}
        try:
            r["regression"] = clipwise_regression(preds, df)
        except Exception as e:  # pragma: no cover
            log.warning("regression failed for %s: %s", name, e)
        res["models"][name] = r
        rows = [dict(model=name, **g) for a in r["groups"] for g in r["groups"][a]]
        pd.DataFrame(rows).to_csv(path("results", "tables", f"fairness_groups_{tag}_{name.replace('::', '__')}.csv"), index=False)
        drows = [dict(model=name, attribute=a, metric=k, **v) for a, d in r["disparity"].items() for k, v in d.items()]
        pd.DataFrame(drows).to_csv(path("results", "tables", f"fairness_disparity_{tag}_{name.replace('::', '__')}.csv"), index=False)
        log.info("[%s] %s gaps: %s", tag, name, {a: round(r["disparity"][a]["acc_gap"]["value"], 3) for a in attrs})
    save_json(res, path("results", "metrics", f"fairness_{tag}.json"))
    if tag == "baseline":
        _plot_groups(res, names, display, attrs)
    return res


def _plot_groups(res, names, display, attrs):
    fig, axes = plt.subplots(1, len(attrs), figsize=(11, 3.1), sharey=True,
                             gridspec_kw={"width_ratios": [2, 4, 4, 2]})
    for ax, a in zip(axes, attrs):
        groups = [g["group"] for g in res["models"][names[0]]["groups"][a]]
        w = 0.8 / len(names)
        for k, n in enumerate(names):
            G = res["models"][n]["groups"][a]
            acc = np.array([g["accuracy"] for g in G])
            lo = acc - np.array([g["acc_ci_low"] for g in G])
            hi = np.array([g["acc_ci_high"] for g in G]) - acc
            x = np.arange(len(groups)) + (k - (len(names) - 1) / 2) * w
            comp = np.array([g.get("in_gap", True) for g in G])
            ax.errorbar(x[comp], acc[comp], yerr=[lo[comp], hi[comp]], fmt="o", color=MODEL_COLORS[display[n]], markersize=5,
                        capsize=2, label=display[n], linewidth=1.2)
            if (~comp).any():   # groups with < min speakers: shown hollow, excluded from gap statistics
                ax.plot(x[~comp], acc[~comp], "o", mfc="white", mec=MODEL_COLORS[display[n]], markersize=5)
        nspk = [g["n_speakers"] for g in res["models"][names[0]]["groups"][a]]
        ax.set_xticks(range(len(groups)), [f"{g.replace('African American', 'Afr. Am.').replace('Not Hispanic', 'Not Hisp.')}\n(n={s})" for g, s in zip(groups, nspk)], fontsize=7)
        p = res["models"][names[1] if len(names) > 1 else names[0]]["disparity"][a]["acc_gap"]["p_perm"]
        ax.set_title(f"{a}", fontsize=9)
    axes[0].set_ylabel("Accuracy (95% speaker-bootstrap CI)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(names), fontsize=8, bbox_to_anchor=(0.5, 1.06))
    axes[2].text(0.98, 0.02, "hollow = fewer than 5 actors,\nnot used in gap statistics", transform=axes[2].transAxes,
                 ha="right", va="bottom", fontsize=6.5, color=TEXT2)
    save(fig, "fairness_groups.png")
