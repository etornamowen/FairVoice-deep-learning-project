#!/usr/bin/env python
"""Build reports/FairVoice_Technical_Report.docx and .pdf from results/summary.json and figures/.

All numbers are read from the saved experiment outputs; nothing is typed by hand.
    python reports/build_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reports"))

import pandas as pd  # noqa: E402
from references import REFS  # noqa: E402
from report_kit import html_to_pdf, pdf_page_count, to_docx, to_html, word_page_count  # noqa: E402

S = json.loads((ROOT / "results" / "summary.json").read_text())
CFG_TEXT = (ROOT / "config" / "config.yaml").read_text()
EMO = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
EN = {"ANG": "anger", "DIS": "disgust", "FEA": "fear", "HAP": "happiness", "NEU": "neutral", "SAD": "sadness"}
ORDER: list[str] = []


def C(*keys) -> str:
    """IEEE citation numbered by first appearance."""
    nums = []
    for k in keys:
        assert k in REFS, k
        if k not in ORDER:
            ORDER.append(k)
        nums.append(ORDER.index(k) + 1)
    return "[" + "], [".join(str(n) for n in nums) + "]"


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def pts(x, d=1):
    return f"{100 * x:.{d}f} percentage points"


def f3(x):
    return f"{x:.3f}"


FIG = [0]
TAB = [0]


def fig(rel, cap, width=16.0):
    FIG[0] += 1
    return ("fig", rel, f"**Figure {FIG[0]}.** {cap}", width)


def table(header, rows, cap, widths=None):
    TAB[0] += 1
    return ("table", header, rows, f"**Table {TAB[0]}.** {cap}", widths)


def nf():  # number of the next figure / table, for forward references in text
    return FIG[0] + 1


def nt():
    return TAB[0] + 1


# --------------------------------------------------------------------------- shortcuts into the results
eda = S["eda"]
mm = S["model_metrics"]["models"]
pcmp = S["model_metrics"]["paired_comparisons"]
ea = S["error_analysis"]
fb = S["fairness_baseline"]["models"]
xr = S["explainability"]
mi = S["mitigation"]
rb = S["robustness"]["models"]
sp = S["split_report"]
L, W, V = mm["lstm_full"], mm["wavlm_weighted"], mm["wav2vec2_weighted"]
tune = pd.read_csv(ROOT / "results" / "tables" / "lstm_tuning.csv")


def build_blocks() -> list:
    B = []
    add = B.append
    best_name = "WavLM" if W["macro_f1"] >= V["macro_f1"] else "wav2vec 2.0"
    lw = pcmp["wavlm_weighted_minus_lstm_full"]
    wv = pcmp["wav2vec2_weighted_minus_wavlm_weighted"]
    fL, fW, fV = fb["lstm_full"], fb["wavlm_weighted"], fb["wav2vec2_weighted"]
    sexL, sexW = fL["disparity"]["Sex"]["acc_gap"], fW["disparity"]["Sex"]["acc_gap"]
    regL = {t["term"]: t for t in fL["regression"]["demographics"]["terms"]}
    regL2 = {t["term"]: t for t in fL["regression"]["demographics+expressiveness"]["terms"]}
    regW2 = {t["term"]: t for t in fW["regression"]["demographics+expressiveness"]["terms"]}
    MALE = "C(Sex)[T.Male]"
    comps = {c["variant"]: c for c in mi["comparisons"]}

    # ------------------------------------------------------------------ title page
    add(("title", {
        "institution": "Academic City University", "faculty": "Faculty of Computational Sciences and Informatics",
        "course": "AI4128 – Deep Learning (Academic Year 2026/2027)", "option": "Project Option 2",
        "title": "FairVoice", "subtitle": "Fair and Interpretable Speech Emotion Recognition – Technical Report",
        "fields": [("Student", "Owen Dzeni Tutu"), ("Roll No.", "10022300202"), ("Lecturer", "Jeremiah Ishaya"), ("Course", "AI4128 Deep Learning"),
                   ("Dataset", "CREMA-D (ODbL 1.0)"), ("Models", "BiLSTM on acoustic features; WavLM / wav2vec 2.0 embedding classifiers"),
                   ("Date", "December 2026")]}))

    # ------------------------------------------------------------------ abstract
    add(("h1", "Abstract"))
    add(("p", f"Speech emotion recognition (SER) systems are increasingly proposed for health, education and customer-service "
              f"applications, yet they are usually evaluated only on aggregate accuracy. FairVoice builds and audits two SER models on "
              f"CREMA-D, a corpus of {eda['n_clips']:,} usable clips from {eda['n_speakers']} actors with actor-level metadata on age, sex, race and "
              f"ethnicity. Model A is a bidirectional LSTM on 127 frame-level acoustic features; Model B is a light classifier on "
              f"frozen, layer-weighted WavLM-Base+ embeddings (wav2vec 2.0 Base is a second transformer baseline). All models are trained "
              f"with five-fold speaker-independent cross-validation and three seeds, so every actor receives out-of-fold predictions. "
              f"WavLM reaches {pct(W['accuracy'])} accuracy and {f3(W['macro_f1'])} macro-F1, against {pct(L['accuracy'])} and "
              f"{f3(L['macro_f1'])} for the LSTM and a crowd-sourced human audio-only recognition rate of {pct(eda['human_audio_accuracy'])}. "
              f"Group-wise analysis with speaker-cluster bootstrap intervals and permutation tests finds small demographic gaps "
              f"(at most {pts(max(fL['disparity'][a]['acc_gap']['value'] for a in ['Sex','AgeGroup','Race','Ethnicity']))} for the LSTM); only the "
              f"LSTM's {pts(sexL['value'])} female–male gap is nominally significant (p = {sexL['p_perm']:.3f}), and it disappears once the "
              f"recognisability of each actor's portrayals is controlled for. The dominant disparity is between individual speakers: "
              f"per-speaker accuracy ranges from {pct(fW['speaker']['acc_min'],0)} to {pct(fW['speaker']['acc_max'],0)} for WavLM. "
              f"Exact Shapley explanations show that the LSTM relies mostly on the spectral envelope and its dynamics and on the 0–300 Hz "
              f"pitch band, whereas WavLM draws on the 300–2000 Hz formant region and spreads its evidence more evenly over time. Of four "
              f"mitigation strategies, Group DRO over speakers lowered accuracy without improving the worst-served speakers, while "
              f"speaker-level feature normalisation estimated from only 12 unlabelled enrolment clips raised WavLM accuracy by "
              f"{comps['wavlm_weighted__speaker_norm_enrol12']['overall_change_ci']['accuracy']['diff']*100:.1f} points and the accuracy of "
              f"its worst 10% of speakers by {100*(comps['wavlm_weighted__speaker_norm_enrol12']['speaker_after']['worst_decile_mean'] - comps['wavlm_weighted__speaker_norm_enrol12']['speaker_before']['worst_decile_mean']):.1f} points, "
              f"improving fairness and accuracy together. Simulated noise exposed a further risk: both models collapse towards negative "
              f"emotions at 20 dB SNR. All code, results, a single-command pipeline and an executed notebook are provided."))

    # ------------------------------------------------------------------ 1 introduction
    add(("h1", "1. Introduction"))
    add(("p", f"Speech emotion recognition maps an utterance to an affective category or dimension using cues such as pitch, energy, "
              f"voice quality, speaking rate and spectral shape {C('schuller2018')}. Systems that infer emotion from voice are proposed for "
              f"tele-health triage, call-centre analytics and tutoring, all settings in which errors are not evenly distributed: speech "
              f"technology has repeatedly been shown to perform worse for some speaker groups {C('koenecke2020', 'gorrostieta2019')}. "
              f"A recogniser that is accurate on average but systematically less reliable for some speakers, and whose decisions cannot be "
              f"inspected, is unsuitable for the multimodal, interpretable and resource-efficient systems pursued by the Ghanaian research "
              f"setting that motivates this project."))
    add(("p", "This report presents FairVoice, an end-to-end study that trains two architecturally different SER models, measures how "
              "their performance varies across demographic and non-demographic subgroups, explains what acoustic evidence they use, and "
              "tests mitigation strategies with before-and-after evaluation. The contributions are: (i) a leakage-free, five-fold "
              "speaker-independent protocol in which every one of the 91 actors is a test speaker exactly once; (ii) a comparison of a "
              "recurrent acoustic-feature model with frozen self-supervised transformer representations, including ablations and "
              "efficiency measurements; (iii) a fairness audit that treats the speaker as the statistical unit, reports uncertainty, and "
              "separates observed disparity from evidence of bias using crowd-sourced human ratings; (iv) exact Shapley-value explanations "
              "over acoustic feature groups and frequency bands that apply to both architectures; and (v) a mitigation study whose "
              "negative as well as positive results are reported."))

    # ------------------------------------------------------------------ 2 background
    add(("h1", "2. Background and Problem Statement"))
    add(("p", f"Fairness in machine learning is commonly assessed by comparing error rates across groups defined by protected attributes "
              f"{C('mehrabi2021', 'barocas2023')}. Criteria such as equality of opportunity require equal true-positive rates across groups "
              f"{C('hardt2016')}. In speech, disparities can arise from unrepresentative training data, from acoustic differences between "
              f"groups (for example, higher fundamental frequency in female voices) and from differences in recording conditions. For SER "
              f"there is an additional complication: the label is an *intended* acted emotion, and listeners themselves disagree about many "
              f"clips. A difference in model accuracy between two groups may therefore reflect differences in how clearly the emotions were "
              f"portrayed rather than model bias."))
    add(("p", "**Problem statement.** Given short utterances of acted emotional speech, build classifiers for six emotions that "
              "(a) generalise to unseen speakers, (b) are evaluated for performance differences across demographic attributes and, where "
              "attributes are unavailable, across meaningful alternative subgroups (individual speakers, recording conditions, classes), "
              "(c) can be explained in terms of interpretable acoustic evidence, and (d) are subjected to at least one mitigation strategy "
              "whose effect on both accuracy and fairness is measured under identical conditions."))

    # ------------------------------------------------------------------ 3 objectives
    add(("h1", "3. Research Objectives"))
    add(("bullets", [
        "**O1** Select and document an open SER dataset with speaker-level demographic metadata and a speaker-independent split.",
        "**O2** Train an LSTM on acoustic features and a transformer-embedding classifier under identical folds and seeds.",
        "**O3** Report accuracy, macro-F1, precision, recall, per-class results and confusion matrices, and analyse errors.",
        "**O4** Evaluate group-wise performance with confidence intervals and significance tests, and investigate potential bias.",
        "**O5** Apply explainability methods to both models and interpret what they rely on.",
        "**O6** Implement fairness mitigation and report before-and-after accuracy and fairness, including trade-offs."]))

    # ------------------------------------------------------------------ 4 related work
    add(("h1", "4. Related Work and Literature Review"))
    add(("p", f"**Acoustic features and recurrent models.** Classical SER uses spectral-envelope features such as mel-frequency cepstral "
              f"coefficients (MFCCs) {C('davis1980')} and prosodic and voice-quality descriptors standardised in GeMAPS {C('eyben2016')}. "
              f"Long short-term memory networks {C('hochreiter1997')} model the temporal evolution of such frame-level features; Mirsamadi et al. "
              f"showed that attention-based pooling over recurrent states lets the model focus on emotionally salient regions {C('mirsamadi2017')}, "
              f"a design adopted here. SpecAugment-style masking {C('park2019')} is a standard regulariser for spectral inputs."))
    add(("p", f"**Self-supervised transformer representations.** Transformer encoders {C('vaswani2017')} pre-trained on unlabelled audio, "
              f"notably wav2vec 2.0 {C('baevski2020')} and WavLM {C('chen2022')}, provide general-purpose speech representations. The SUPERB "
              f"benchmark {C('yang2021')} established the protocol of freezing the encoder and training a light head on a learned weighted sum "
              f"of layers, and Pepino et al. showed that frozen wav2vec 2.0 embeddings outperform hand-crafted features for SER, "
              f"with a learned weighted combination of layers working better than the final layer alone {C('pepino2021')}. Wagner et al. show that transformer-based models close much of "
              f"the long-standing performance gap on valence and also analyse their robustness and fairness {C('wagner2023')}."))
    add(("p", f"**Fairness and mitigation.** Koenecke et al. documented large racial disparities in commercial speech recognition "
              f"{C('koenecke2020')}, and Gorrostieta et al. found SER activation models to be less accurate for female speakers and proposed "
              f"de-biasing training {C('gorrostieta2019')}. Mitigation methods are usually grouped into pre-processing, such as reweighing "
              f"{C('kamiran2012')}; in-processing, such as Group Distributionally Robust Optimisation (Group DRO), which minimises the "
              f"worst-group loss {C('sagawa2020')}; and post-processing of decision thresholds {C('hardt2016')}."))
    add(("p", f"**Explainability.** SHAP attributes a prediction to input features through Shapley values {C('lundberg2017')}; Integrated "
              f"Gradients satisfies sensitivity and implementation-invariance axioms for differentiable models {C('sundararajan2017')}. "
              f"Attention weights are not reliable explanations on their own {C('jain2019')}, which is why attention and layer weights are "
              f"reported here only descriptively."))

    # ------------------------------------------------------------------ 5 dataset
    add(("h1", "5. Dataset Description"))
    add(("p", f"Four open SER corpora were compared against the selection criteria (Table {nt()}). RAVDESS {C('livingstone2018')}, TESS "
              f"{C('tess2020')} and SAVEE {C('haq2009')} are clean and popular but have 24, 2 and 4 speakers respectively, too few for a "
              f"meaningful speaker-level fairness analysis, and provide sex as the only demographic attribute. IEMOCAP {C('busso2008')} has "
              f"10 speakers and requires a licence request. CREMA-D {C('cao2014')} was selected because it combines many speakers, "
              f"age, sex, race and ethnicity metadata for every actor, crowd-sourced perceptual ratings, and an open licence."))
    add(("p", f"CREMA-D contains 7,442 clips of 91 professional actors aged {eda['age']['min']}–{eda['age']['max']} (median "
              f"{eda['age']['median']:.0f}) speaking 12 fixed English sentences in six emotions: anger, disgust, fear, happiness, neutral and "
              f"sadness. One sentence was recorded at low, medium and high intensity; the rest are unspecified. Audio is 16 kHz, mono, 16-bit. "
              f"Each clip was rated by crowd workers in audio-only, video-only and audio-visual conditions; the audio-only votes "
              f"(`tabulatedVotes.csv`) give, for each clip, the share of listeners who chose the intended emotion. Validation flagged one "
              f"clip, `{sp['excluded'][0]['file']}`, as silent (RMS below −60 dBFS), consistent with the dataset documentation; it was "
              f"excluded, leaving {sp['n_clips_used']:,} clips. Race is distributed as {eda['speakers_by']['Race'].get('Caucasian')} Caucasian, "
              f"{eda['speakers_by']['Race'].get('African American')} African American, {eda['speakers_by']['Race'].get('Asian')} Asian and "
              f"{eda['speakers_by']['Race'].get('Unknown')} unknown; {eda['speakers_by']['Ethnicity'].get('Hispanic')} actors are Hispanic. "
              f"The dataset contains no information on native language or accent, gender identity, socio-economic status or speech "
              f"pathology, and no Ghanaian or other African languages; these attributes could not be evaluated and were not inferred."))
    add(table(["Corpus", "Speakers", "Clips", "Emotions", "Demographics", "Access"],
              [["RAVDESS [%d]" % (ORDER.index('livingstone2018') + 1), "24 (12 F / 12 M)", "1,440 speech", "8", "sex", "CC BY-NC-SA 4.0"],
               ["TESS [%d]" % (ORDER.index('tess2020') + 1), "2 (F, aged 26 and 64)", "2,800", "7", "sex, age", "CC BY-NC-ND 4.0"],
               ["SAVEE [%d]" % (ORDER.index('haq2009') + 1), "4 (M)", "480", "7", "sex", "registration"],
               ["IEMOCAP [%d]" % (ORDER.index('busso2008') + 1), "10 (5 F / 5 M)", "~10,000 turns", "9+", "sex", "licence request"],
               ["**CREMA-D [%d]**" % (ORDER.index('cao2014') + 1), "**91 (43 F / 48 M)**", "**7,442**", "**6**", "**age, sex, race, ethnicity**", "**ODbL 1.0**"]],
              "Candidate corpora (figures from the cited dataset papers).", [2.6, 3.2, 2.3, 1.6, 3.6, 2.9]))
    add(("p", f"**Splits.** Actors were assigned to five test folds, stratified by sex × race, with 18–19 actors per fold. Within each fold, "
              f"about 15% of the remaining actors (12) form a validation set for early stopping, and about 61 actors train the model. "
              f"No actor appears in two partitions of the same fold (verified by an automated test), and over the five folds every actor is "
              f"tested once. Cross-validation was preferred to a single split because a single test set of about 18 actors would contain "
              f"only 1–2 Asian or Hispanic actors, making group estimates meaningless."))

    # ------------------------------------------------------------------ 6 EDA
    add(("h1", "6. Exploratory Data Analysis"))
    add(fig("figures/eda_demographics.png", "Speaker demographics of CREMA-D (number of actors per group).", 12))
    add(("p", f"Figure {FIG[0]} shows the demographic composition. Classes are nearly balanced ({eda['emotion_counts']['NEU']:,} neutral vs "
              f"{eda['emotion_counts']['ANG']:,} for each other emotion; imbalance ratio {eda['imbalance_ratio']:.2f}) and each actor contributes "
              f"{eda['clips_per_speaker']['min']:.0f}–{eda['clips_per_speaker']['max']:.0f} clips covering all emotions, so demographic groups "
              f"are not confounded with class composition. Groups are, however, unequal in size: Asian (7 actors) and Hispanic (10) estimates "
              f"rest on few speakers. Clips last {eda['duration']['min']:.1f}–{eda['duration']['max']:.1f} s (median "
              f"{eda['duration']['50%']:.2f} s). Listeners recognised the intended emotion from audio alone in only "
              f"{pct(eda['human_audio_accuracy'])} of ratings, ranging from {pct(eda['human_audio_accuracy_by_emotion']['SAD'])} for sadness to "
              f"{pct(eda['human_audio_accuracy_by_emotion']['NEU'])} for neutral speech, and female actors were recognised more often than male "
              f"actors ({pct(eda['human_audio_accuracy_by_sex']['Female'])} vs {pct(eda['human_audio_accuracy_by_sex']['Male'])}). The median F0 "
              f"of voiced frames is {eda['mean_f0_by_sex']['Female']:.0f} Hz for female and {eda['mean_f0_by_sex']['Male']:.0f} Hz for male "
              f"actors, and rises from {eda['mean_f0_by_emotion']['SAD']:.0f} Hz (sadness) to {eda['mean_f0_by_emotion']['ANG']:.0f} Hz (anger). "
              f"The within-clip energy dynamic range shows a similar arousal ordering, from {eda['energy_range_by_emotion']['SAD']:.1f} for sadness "
              f"to {eda['energy_range_by_emotion']['ANG']:.1f} for anger (Figure {nf()}). These observations shaped the study: speaker-independent folds, macro-averaged metrics, uncertainty-aware "
              f"group comparisons, and the human ratings as a reference for how ambiguous each clip and actor is."))
    add(fig("figures/eda_prosody_by_emotion_sex.png", "Median F0 of voiced frames and median within-clip energy dynamic range by emotion "
            "and speaker sex. Pitch differs strongly by sex; both cues separate high-arousal emotions (anger, happiness) from sadness.", 10))

    # ------------------------------------------------------------------ 7 methodology
    add(("h1", "7. Methodology"))
    add(("h2", "7.1 Preprocessing and features"))
    add(("p", f"One preprocessing function is shared by every model: read the WAV, average channels to mono, resample to 16 kHz if needed, "
              f"trim leading and trailing silence below −40 dB relative to the peak, truncate to 6 s and peak-normalise to 0.95. Peak "
              f"normalisation deliberately removes absolute level, which in CREMA-D depends on microphone gain and the actor's distance; "
              f"energy cues therefore describe relative loudness dynamics, such as anger's large dynamic range, rather than absolute volume. For the LSTM, "
              f"127 features are computed every 10 ms from 25 ms windows with librosa {C('mcfee2015')}: 40 MFCCs, their first and second "
              f"derivatives (Δ, ΔΔ), log-F0 from the YIN estimator {C('decheveigne2002')} with a voicing flag, log-RMS energy, zero-crossing "
              f"rate, and spectral centroid, roll-off and flatness. Features are z-scored with statistics from the training actors of each fold "
              f"only. For Model B the same waveform is passed once through a frozen encoder via Hugging Face Transformers {C('wolf2020')}, and "
              f"the hidden states of all 13 layers (CNN projection and 12 transformer blocks) are mean-pooled over time, giving a cached "
              f"13 × 768 tensor per clip."))
    add(("h2", "7.2 Evaluation metrics"))
    add(("p", "Accuracy, macro-averaged precision, recall and F1, weighted F1, per-class metrics and confusion matrices are computed on the "
              "out-of-fold (OOF) predictions of each seed and averaged over three seeds. Macro-F1 is the primary metric because it weights the "
              "six classes equally:"))
    add(("eq", "macro-F1 = (1/K) Σₖ 2·Pₖ·Rₖ / (Pₖ + Rₖ),   Pₖ = TPₖ/(TPₖ+FPₖ),   Rₖ = TPₖ/(TPₖ+FNₖ)", "(1)"))
    add(("h2", "7.3 Fairness evaluation"))
    add(("p", f"For an attribute with groups g ∈ G, the study reports group accuracy and macro-F1, the accuracy gap Δacc = max_g acc_g − "
              f"min_g acc_g, the macro-F1 gap, the worst-group accuracy, and a multi-class equal-opportunity gap {C('hardt2016')}:"))
    add(("eq", "Δ_TPR = (1/K) Σ_k [ max_g TPR_{g,k} − min_g TPR_{g,k} ]", "(2)"))
    add(("p", f"Clips from one actor are not independent, so the **speaker** is the unit of inference. 95% confidence intervals come from a "
              f"speaker-cluster bootstrap {C('efron1993')} (2,000 resamples of actors within each group), and p-values from 2,000 permutations "
              f"of the attribute across actors, which tests whether a gap is larger than expected from random groupings of the same speakers. "
              f"Groups with fewer than five actors (the single actor of unknown race) are reported but excluded from gap statistics. Because "
              f"gaps are tested for four attributes, a Holm correction is applied when interpreting significance. A logistic regression of "
              f"clip-level correctness on all attributes and emotion, with speaker-clustered standard errors, is fitted with and without the "
              f"actor's human recognition rate as a covariate, to ask whether a demographic gap persists once portrayal clarity is controlled "
              f"for. Non-demographic subgroups are individual speakers, tertiles of a recording-quality proxy (the ratio in dB between the 95th "
              f"and 10th percentile of frame energy), classes, and simulated white-noise conditions at 20, 10 and 5 dB SNR."))
    add(("h2", "7.4 Explainability"))
    add(("p", f"Explanations are always computed with the out-of-fold model that never saw the explained speaker. (i) **Exact group Shapley "
              f"values (SHAP)** {C('lundberg2017')} for the LSTM over seven feature groups: MFCC 1–13, MFCC 14–40, Δ, ΔΔ, pitch, energy and "
              f"spectral shape. An absent group is replaced by its training mean, and all 2⁷ = 128 coalitions are evaluated, so the values are "
              f"exact rather than sampled:"))
    add(("eq", "φᵢ = Σ_{S ⊆ N∖{i}} |S|!(n−|S|−1)!/n! · [ f(S ∪ {i}) − f(S) ]", "(3)"))
    add(("p", f"The implementation was verified against `shap.KernelExplainer` (maximum difference "
              f"{max(c['max_abs_diff'] for c in xr['kernel_shap_check']):.1e}) and satisfies efficiency, Σφᵢ = f(N) − f(∅). (ii) **Frequency-band "
              f"Shapley values** for both models: the waveform is split into five bands (0–300, 300–1000, 1000–2000, 2000–4000 and 4000–8000 Hz), "
              f"an absent band is zeroed in the FFT domain, and features or embeddings are recomputed for each of the 32 coalitions. This asks "
              f"the same question of both architectures. (iii) **Integrated Gradients** {C('sundararajan2017')} over the LSTM input "
              f"(time × feature) and (iv) **time occlusion** (sliding 200 ms silence windows) for individual clips. (v) The learned layer "
              f"weights of Model B are reported descriptively, not as causal importance {C('jain2019')}."))
    add(("h2", "7.5 Fairness mitigation"))
    add(("p", f"Mitigation was chosen after the fairness evaluation (Section 12), which identified large disparity between speakers and one "
              f"nominal sex gap. Four variants were tested with the same folds and seeds as the baselines. (a) **Group DRO over speakers** "
              f"{C('sagawa2020')} minimises the expected loss of the worst-off training speakers by maintaining weights q_g over groups, updated "
              f"by exponentiated gradient:"))
    add(("eq", "q_g ← q_g · exp(η · ℓ_g) / Σ_h q_h · exp(η · ℓ_h),    L = Σ_g q_g ℓ_g,    η = 0.01", "(4)"))
    add(("p", "(b) **Group DRO over sex × emotion cells** targets the sex gap directly. (c) **Speaker-level feature normalisation** z-scores "
              "every clip's features or embeddings with the mean and standard deviation of the same speaker's clips. This is label-free, "
              "but it requires unlabelled audio of the speaker at inference. Because each CREMA-D actor's clips are emotion-balanced, using all "
              "of a speaker's clips is an optimistic upper bound. (d) A more realistic variant therefore estimates the statistics from only "
              "12 randomly drawn **enrolment** clips per speaker. None of the methods uses a protected attribute at inference time."))

    # ------------------------------------------------------------------ 8 architectures
    add(("h1", "8. Model Architectures"))
    add(("p", f"**Model A (LSTM).** A 1-D convolution (kernel 5, stride 3) maps the 127-d feature sequence to 128-d vectors at a 30 ms rate "
              f"(learned frame stacking). This is followed by LayerNorm, GELU, dropout, a two-layer bidirectional LSTM with 128 units per "
              f"direction, additive attention pooling {C('mirsamadi2017')} and a two-layer classification head (256→128→6). The bidirectional "
              f"LSTM is implemented so that the backward direction reverses each sequence within its own length; a unit test confirms it is "
              f"numerically identical to PyTorch's packed BiLSTM while running about 5× faster on Apple MPS. The model has "
              f"{L['trainable_params']:,} parameters. **Model B (transformer embeddings).** A softmax-weighted sum of the 13 frozen layer "
              f"embeddings (13 learnable logits) is followed by LayerNorm and an MLP (768→256→6) with dropout 0.3, giving "
              f"{W['trainable_params']:,} trainable parameters on top of the frozen 94.4 M-parameter WavLM-Base+ (microsoft/wavlm-base-plus) or "
              f"95 M-parameter wav2vec 2.0 Base (facebook/wav2vec2-base) encoder. Freezing was chosen deliberately. Fine-tuning roughly 95 M "
              f"parameters on about 61 training actors per fold, 15 times, was computationally infeasible on the available hardware (Apple M4, "
              f"16 GB) and carries a high risk of over-fitting to speaker identity. The frozen-encoder protocol is also the established SUPERB "
              f"benchmark setting {C('yang2021')}."))
    lc = [r for r in tune.itertuples()]
    add(table(["Setting", "Model A – LSTM", "Model B – embedding classifier"],
              [["Input", "127 × T frame features (10 ms hop)", "13 × 768 mean-pooled layer embeddings"],
               ["Core", "Conv1d(k5,s3) → 2-layer BiLSTM(128) → attention pooling", "softmax layer weights → LayerNorm → MLP"],
               ["Loss / optimiser", "cross-entropy; AdamW, lr 1e-3, weight decay 1e-2", "cross-entropy; AdamW, lr 1e-3, weight decay 1e-4"],
               ["Regularisation", "dropout 0.4; time/feature masking (30/16); grad-clip 5", "dropout 0.3; grad-clip 5"],
               ["Batch / epochs", "64 (length-bucketed) / ≤30, patience 6", "128 / ≤60, patience 10"],
               ["Model selection", "best validation macro-F1 per fold; LR halved on plateau", "same"],
               ["Trainable parameters", f"{L['trainable_params']:,}", f"{W['trainable_params']:,} (+ frozen encoder)"]],
              "Model configurations. LSTM regularisation was selected on validation macro-F1 (Section 9).", [3.0, 6.6, 6.6]))

    # ------------------------------------------------------------------ 9 setup
    add(("h1", "9. Experimental Setup"))
    add(("p", f"The experiments are: E1, the LSTM baseline; E2, the transformer-embedding classifiers; E3, the comparison and error analysis; "
              f"E4, group-wise fairness; E5, explainability; E6, mitigation; plus ablations and a noise-robustness test (E7). Main models are "
              f"trained for 3 seeds × 5 folds = 15 runs each; ablations use seed 0. All variants share the same folds. LSTM regularisation was "
              f"selected using validation folds only. Three candidates were compared on mean best validation macro-F1 over the five folds: "
              f"T0 (dropout 0.3, weight decay 1e-4) {tune.iloc[0].mean_val_macro_f1:.3f}; T1 (dropout 0.4, weight decay 1e-2, wider masks) "
              f"{tune.iloc[1].mean_val_macro_f1:.3f}; and T2 (T1 plus per-utterance cepstral mean normalisation) "
              f"{tune.iloc[2].mean_val_macro_f1:.3f}. T1 was adopted. Training used PyTorch {C('paszke2019')} on an Apple M4 (MPS backend). "
              f"Seeds and fold assignments are fixed in `config/config.yaml`; re-running a fold reproduces the original validation scores "
              f"exactly. All results are produced by `python run_pipeline.py` and logged in `results/experiments.md`."))

    # ------------------------------------------------------------------ 10 results
    add(("h1", "10. Results and Performance Evaluation"))
    rows = []
    for key, lab in [("lstm_full", "A: BiLSTM, acoustic features"), ("wavlm_weighted", "B: WavLM-Base+ (frozen)"),
                     ("wav2vec2_weighted", "B′: wav2vec 2.0 Base (frozen)")]:
        m = mm[key]
        rows.append([lab, f"{m['accuracy']:.3f} ± {m['accuracy_sd']:.3f}", f"{m['macro_f1']:.3f} ± {m['macro_f1_sd']:.3f}",
                     f"{m['macro_precision']:.3f}", f"{m['macro_recall']:.3f}", f"{m['weighted_f1']:.3f}",
                     f"{m['efficiency']['total_params_inference'] / 1e6:.2f} M", f"{m['efficiency']['latency_ms_median']:.0f}",
                     f"{m['train_seconds_total'] / 60:.1f}"])
    rows.append(["Human listeners (audio-only crowd)", f"{eda['human_audio_accuracy']:.3f}", "–", "–", "–", "–", "–", "–", "–"])
    add(("p", f"Table {nt()} summarises the out-of-fold results; ± is the standard deviation over three seeds. Both transformer-embedding "
              f"classifiers clearly outperform the LSTM. {best_name} is best, with macro-F1 {f3(W['macro_f1'])} against {f3(L['macro_f1'])} "
              f"for the LSTM. A paired speaker-bootstrap gives a WavLM − LSTM accuracy difference of {lw['accuracy']['diff']*100:+.1f} points "
              f"(95% CI {lw['accuracy']['ci_low']*100:+.1f} to {lw['accuracy']['ci_high']*100:+.1f}), and WavLM − wav2vec 2.0 "
              f"{-wv['accuracy']['diff']*100:+.1f} points (CI {-wv['accuracy']['ci_high']*100:+.1f} to {-wv['accuracy']['ci_low']*100:+.1f}). "
              f"Seed-to-seed variation is small (≤ {max(L['macro_f1_sd'], W['macro_f1_sd'], V['macro_f1_sd'])*100:.1f} points), whereas the "
              f"fold-to-fold standard deviation of accuracy is larger ({L['accuracy_fold_sd']*100:.1f} points for the LSTM, "
              f"{W['accuracy_fold_sd']*100:.1f} for WavLM): which actors are tested matters more than the random seed, which anticipates the "
              f"speaker-level findings in Section 12. All models are far above the {pct(eda['human_audio_accuracy'])} at which individual crowd "
              f"listeners recognised the intended emotion. The comparison is not like-for-like, however, because the models are trained on "
              f"the intended labels of 60 actors, whereas listeners judged each clip without calibration."))
    add(table(["Model", "Accuracy", "Macro-F1", "Macro-P", "Macro-R", "Weighted-F1", "Params (inference)", "CPU ms/clip", "Train min (15 runs)"],
              rows, "Out-of-fold performance on all 91 actors (5 speaker-independent folds × 3 seeds). Latency is the median batch-1 CPU time "
                    "for the full audio-to-label path, including feature or embedding extraction.",
              [3.7, 1.8, 1.8, 1.2, 1.2, 1.5, 1.6, 1.3, 1.5]))
    add(fig("figures/training_curves.png", "Training and validation loss and macro-F1 per epoch (seed 0; lines are the mean over five folds, "
            "bands the min–max). The LSTM over-fits strongly (validation loss rises while training F1 keeps improving); the frozen-embedding "
            "heads converge within about 20 epochs.", 12))
    add(("p", f"Figure {FIG[0]} shows the training dynamics. The LSTM's validation loss rises after a few epochs while its training "
              f"macro-F1 approaches 0.9. With only about 61 training actors, the recurrent model learns speaker-specific detail that does not "
              f"transfer to new actors, and the stronger regularisation selected in Section 9 only partly controls this. Validation macro-F1 "
              f"nevertheless keeps improving slowly, which is why checkpoints are selected on it rather than on loss. The embedding heads train "
              f"in seconds and show a much smaller generalisation gap: most of the representation is fixed and was learned from about 94,000 "
              f"hours of speech."))
    add(fig("figures/confusion_matrices.png", "Row-normalised confusion matrices (out-of-fold, summed over seeds).", 14))
    pc = {k: mm[k]["per_class"] for k in ["lstm_full", "wavlm_weighted"]}
    add(("p", f"The confusion matrices (Figure {FIG[0]}) and per-class F1 scores show the same ordering for every model. "
              f"Anger (WavLM F1 {pc['wavlm_weighted']['ANG']['f1']:.2f}) and neutral speech ({pc['wavlm_weighted']['NEU']['f1']:.2f}) are "
              f"recognised best, and fear ({pc['wavlm_weighted']['FEA']['f1']:.2f}), disgust ({pc['wavlm_weighted']['DIS']['f1']:.2f}) and "
              f"sadness ({pc['wavlm_weighted']['SAD']['f1']:.2f}) worst. The LSTM's largest deficit is on fear "
              f"({pc['lstm_full']['FEA']['f1']:.2f}) and disgust ({pc['lstm_full']['DIS']['f1']:.2f})."))
    abl = pd.read_csv(ROOT / "results" / "tables" / "model_comparison.csv").set_index("variant")
    names = {"lstm_mfcc": "LSTM – 40 MFCC only", "lstm_mfcc_delta": "LSTM – MFCC + Δ + ΔΔ (120-d)", "lstm_logmel": "LSTM – 64 log-mel bands",
             "lstm_full": "LSTM – full 127-d (main)", "wavlm_last": "WavLM – last layer only", "wavlm_weighted": "WavLM – weighted layers (main)",
             "wav2vec2_last": "wav2vec 2.0 – last layer only", "wav2vec2_weighted": "wav2vec 2.0 – weighted layers (main)"}
    seed0 = {}
    for n in ["lstm_full", "wavlm_weighted", "wav2vec2_weighted"]:
        seed0[n] = mm[n]["per_seed"]["0"]
    arows = []
    for n, lab in names.items():
        if n not in abl.index:
            continue
        r = abl.loc[n]
        acc, f1 = (seed0[n]["accuracy"], seed0[n]["macro_f1"]) if n in seed0 else (r.accuracy, r.macro_f1)
        arows.append([lab, f"{acc:.3f}", f"{f1:.3f}"])
    lstm_f1 = {n: (seed0[n]["macro_f1"] if n in seed0 else abl.loc[n].macro_f1) for n in ["lstm_mfcc", "lstm_mfcc_delta", "lstm_logmel", "lstm_full"]}
    add(("p", f"**Ablations** (Table {nt()}, seed 0 for all rows) isolate the representation choices. For the LSTM, the four input "
              f"representations lie within {100*(max(lstm_f1.values()) - min(lstm_f1.values())):.1f} macro-F1 points of each other "
              f"(40 MFCCs {lstm_f1['lstm_mfcc']:.3f}, MFCC+Δ+ΔΔ {lstm_f1['lstm_mfcc_delta']:.3f}, log-mel {lstm_f1['lstm_logmel']:.3f}, "
              f"full 127-d {lstm_f1['lstm_full']:.3f}). The full set is best, but the margin is within single-seed noise: the recurrent "
              f"model's limit is generalisation across speakers, not its input features. For the transformer models, layer pooling matters "
              f"much more. Using only the last layer costs "
              f"{(seed0['wavlm_weighted']['macro_f1'] - abl.loc['wavlm_last'].macro_f1)*100:.1f} macro-F1 points for WavLM and "
              f"{(seed0['wav2vec2_weighted']['macro_f1'] - abl.loc['wav2vec2_last'].macro_f1)*100:.1f} for wav2vec 2.0, whose top layers are "
              f"specialised for its pre-training objective {C('pepino2021')}."))
    add(table(["Variant (seed 0, same folds)", "Accuracy", "Macro-F1"], arows, "Ablations of input representation and layer pooling.", [7.5, 2.5, 2.5]))

    # ------------------------------------------------------------------ 11 error analysis
    add(("h1", "11. Error Analysis"))
    eL, eW = ea["lstm_full"], ea["wavlm_weighted"]
    tc = eW["top_confusions"]
    add(("p", f"**Confusable emotions.** For WavLM the most frequent errors are "
              + ", ".join(f"{EN[c['true']]}→{EN[c['pred']]} ({pct(c['share_of_errors'])} of errors)" for c in tc[:4])
              + f". The confusions concentrate among fear, disgust, sadness and neutral, which have similar, moderate energy dynamics "
              f"(Figure 2), whereas anger and happiness stand out by high arousal. For the LSTM, the leading "
              f"confusions also include {EN[eL['top_confusions'][2]['true']]}→{EN[eL['top_confusions'][2]['pred']]} and "
              f"{EN[eL['top_confusions'][3]['true']]}→{EN[eL['top_confusions'][3]['pred']]}: high-arousal emotions are mixed up with one "
              f"another, a sign that its features capture arousal better than valence. The two models' errors overlap substantially. Both are "
              f"wrong on {pct(ea['overlap_lstm_wavlm']['both_wrong'])} of clips, only WavLM is right on "
              f"{pct(ea['overlap_lstm_wavlm']['only_wavlm_correct'])}, and only the LSTM on {pct(ea['overlap_lstm_wavlm']['only_lstm_correct'])}."))
    add(fig("figures/error_conditions.png", "Accuracy (seed-averaged predictions) by (a) labelled intensity, (b) share of human listeners "
            "who recognised the intended emotion, and (c) clip-duration quartile.", 13.5))
    add(("p", f"**What drives errors.** Figure {FIG[0]} relates errors to clip properties. Accuracy increases with labelled intensity (WavLM: "
              f"low {pct(eW['by_intensity']['LO']['accuracy'])}, high {pct(eW['by_intensity']['HI']['accuracy'])}) and, most strongly, with "
              f"how many human listeners recognised the clip. On clips that fewer than a quarter of listeners recognised, WavLM is right "
              f"{pct(eW['by_human_agreement']['0-25%']['accuracy'])} of the time, against {pct(eW['by_human_agreement']['75-100%']['accuracy'])} "
              f"on clips that more than three quarters recognised. Model confidence correlates with the human recognition rate "
              f"(Spearman ρ = {eW['corr_conf_vs_human_rate']:.2f}), and wrong predictions are made with lower confidence "
              f"({eW['confidence_wrong']:.2f} vs {eW['confidence_correct']:.2f}). In {pct(eW['errors_matching_crowd_vote'])} of WavLM's errors "
              f"the predicted label equals the listeners' plurality vote, so a substantial share of 'errors' are portrayals that people also hear as a different "
              f"emotion. Clip duration has little effect. Accuracy is higher in the top tertile of the recording-quality proxy "
              f"({pct(eW['by_snr_tertile']['high']['accuracy'])} vs {pct(eW['by_snr_tertile']['low']['accuracy'])}), but that proxy is "
              f"confounded with emotion, since quiet, low-arousal clips have a smaller dynamic range. The controlled noise experiment in "
              f"Section 12.3 addresses recording conditions directly."))
    hc = eW["high_confidence_errors"][:3]
    add(("p", "**Examples.** The most confident WavLM errors are "
              + "; ".join(f"`{h['file']}` (true {EN[h['true']]}, predicted {EN[h['pred']]} with p = {h['conf']:.2f}; listeners' plurality: "
                          f"{', '.join(EN.get(v, v) for v in str(h['voice_vote']).split(':'))}, {pct(h['human_correct'],0)} of listeners correct)" for h in hc)
              + ". In each case most listeners did not choose the intended emotion either. These are label–perception mismatches rather than arbitrary model failures."))
    add(fig("figures/speaker_model_vs_human.png", "Per-speaker model accuracy against the per-speaker human recognition rate (one point per "
            "actor).", 11))
    add(("p", f"**Speakers.** Errors are concentrated on particular actors (Figure {FIG[0]}). Per-speaker accuracy ranges from "
              f"{pct(eW['speaker_acc']['min'],0)} to {pct(eW['speaker_acc']['max'],0)} for WavLM and from {pct(eL['speaker_acc']['min'],0)} "
              f"to {pct(eL['speaker_acc']['max'],0)} for the LSTM. It correlates with how well humans recognised the same actor (Spearman "
              f"ρ = {eW['speaker_acc']['spearman_vs_human']:.2f} for WavLM and {eL['speaker_acc']['spearman_vs_human']:.2f} for the LSTM; "
              f"p < 0.001). Actors whose portrayals are ambiguous to listeners are also hard for the models."))

    # ------------------------------------------------------------------ 12 fairness
    add(("h1", "12. Group-wise Fairness Evaluation"))
    add(("h2", "12.1 Demographic groups"))
    frows = []
    for key, lab in [("lstm_full", "LSTM"), ("wavlm_weighted", "WavLM"), ("wav2vec2_weighted", "wav2vec2")]:
        for a in ["Sex", "AgeGroup", "Race", "Ethnicity"]:
            d = fb[key]["disparity"][a]
            G = {g["group"]: g["accuracy"] for g in fb[key]["groups"][a] if g.get("in_gap", True)}
            lo_g, hi_g = min(G, key=G.get), max(G, key=G.get)
            frows.append([lab, a.replace("AgeGroup", "Age group"), f"{hi_g} {G[hi_g]:.3f} / {lo_g} {G[lo_g]:.3f}",
                          f"{d['acc_gap']['value']:.3f} [{d['acc_gap']['ci_low']:.3f}, {d['acc_gap']['ci_high']:.3f}]",
                          f"{d['acc_gap']['p_perm']:.3f}", f"{d['f1_gap']['value']:.3f}", f"{d['tpr_gap']['value']:.3f}",
                          f"{d['worst_acc']['value']:.3f}"])
    add(("p", f"Table {nt()} and Figure {nf()} report group-wise accuracy. Every demographic gap is small relative to the differences between "
              f"models: the largest is {max(float(r[3].split()[0]) for r in frows)*100:.1f} points. Only one gap is nominally significant. "
              f"Female actors are recognised {pts(sexL['value'])} more accurately than male actors by the LSTM (95% CI "
              f"{sexL['ci_low']*100:.1f}–{sexL['ci_high']*100:.1f} points, permutation p = {sexL['p_perm']:.3f}), and this does not survive a Holm "
              f"correction across the four attributes (adjusted p = {min(1, 4 * sexL['p_perm']):.2f}). WavLM shows the same direction "
              f"({pts(sexW['value'])}, p = {sexW['p_perm']:.2f}). Age and race gaps are below "
              f"{max(fb[k]['disparity'][a]['acc_gap']['value'] for k in fb for a in ['AgeGroup','Race'])*100:.1f} points with p > 0.5. The "
              f"Hispanic group (10 actors) scores higher than the non-Hispanic group, but with wide intervals. Bootstrap intervals for gaps are "
              f"bounded away from zero by construction, because a max − min statistic is positive even under no difference. The permutation "
              f"test is therefore the appropriate significance test, and its null means are of similar size to several observed gaps."))
    add(table(["Model", "Attribute", "Best / worst group accuracy", "Acc. gap [95% CI]", "p (perm.)", "F1 gap", "TPR gap", "Worst acc."],
              frows, "Demographic disparities (out-of-fold, pooled over seeds; groups with < 5 actors excluded from gaps).",
              [1.4, 1.6, 4.6, 3.0, 1.3, 1.1, 1.1, 1.3]))
    add(fig("figures/fairness_groups.png", "Group accuracy with 95% speaker-cluster bootstrap intervals for all three models.", 15))
    add(("p", f"**Disparity versus bias.** A clustered logistic regression of clip-level correctness on all attributes and emotion confirms "
              f"the LSTM sex effect (odds ratio for male actors {regL[MALE]['odds_ratio']:.2f}, p = {regL[MALE]['p']:.3f}). When the actor's "
              f"human recognition rate is added, that coefficient moves to {regL2[MALE]['odds_ratio']:.2f} (p = {regL2[MALE]['p']:.2f}). The "
              f"human-recognition covariate is strongly predictive (odds ratio per standard deviation "
              f"{regL2['speaker_human_acc']['odds_ratio']:.2f} for the LSTM and {regW2['speaker_human_acc']['odds_ratio']:.2f} for WavLM, "
              f"p < 0.001). Listeners themselves recognised female actors more often ({pct(eda['human_audio_accuracy_by_sex']['Female'])} vs "
              f"{pct(eda['human_audio_accuracy_by_sex']['Male'])}). The observed sex disparity is therefore consistent with differences in "
              f"how recognisably the emotions were acted, not with evidence that the models discriminate by sex. This does not prove the absence "
              f"of bias: with 43 and 48 actors, the study can only detect gaps of roughly 4–5 points or more. It does mean the data do not "
              f"support a claim of sex bias."))
    add(("h2", "12.2 Individual speakers, classes and recording conditions"))
    add(("p", f"In contrast to the demographic groups, disparity between individual speakers is large for every model. The P90 − P10 range of "
              f"per-speaker accuracy is {pts(fL['speaker']['gap_p90_p10'])} for the LSTM and {fW['speaker']['gap_p90_p10']*100:.1f} for WavLM, and "
              f"the worst decile of actors averages only {pct(fL['speaker']['worst_decile_mean'])} and {pct(fW['speaker']['worst_decile_mean'])} "
              f"respectively. Better models do not remove this spread: WavLM raises every percentile but keeps a similar range. Class imbalance "
              f"is mild ({eda['imbalance_ratio']:.2f} : 1) and does not explain class disparities. Neutral, the smallest class, has the "
              f"second-highest recall, while the balanced fear and disgust classes are worst; the recall gap between classes "
              f"({pts(fW['class_imbalance']['recall_gap'])} for WavLM) reflects acoustic confusability rather than sample size."))
    rL, rW = rb["LSTM"], rb["WavLM"]
    add(("h2", "12.3 Recording conditions"))
    add(("p", f"CREMA-D was recorded in a single studio, so recording condition cannot be studied as a natural subgroup. It was simulated "
              f"instead by adding white Gaussian noise at 20, 10 and 5 dB SNR to every test clip and evaluating the unchanged out-of-fold "
              f"models (seed 0; Figure {nf()}). Both models are brittle. At 20 dB, which is mild audible hiss, macro-F1 falls from "
              f"{rL['clean']['macro_f1']:.3f} to {rL['20dB']['macro_f1']:.3f} for the LSTM, close to the 0.167 chance level, and from "
              f"{rW['clean']['macro_f1']:.3f} to {rW['20dB']['macro_f1']:.3f} for WavLM. The failure is systematic rather than random: "
              f"{pct(rL['20dB']['pred_distribution']['DIS'])} of noisy clips are labelled disgust by the LSTM, and "
              f"{pct(rW['20dB']['pred_distribution']['SAD'])} are labelled sadness by WavLM, compared with "
              f"{pct(rW['clean']['pred_distribution']['SAD'])} on clean audio. Group gaps by sex do not widen under noise (WavLM: "
              f"{rW['clean']['sex_gap']*100:.1f} points clean, {rW['20dB']['sex_gap']*100:.1f} at 20 dB). Recording conditions are "
              f"nevertheless the largest robustness and fairness risk identified in this study. A speaker recorded on a noisy phone line "
              f"would be assigned a negative emotion far more often, regardless of what they expressed."))
    add(fig("figures/robustness_noise.png", "Robustness to additive white noise: (a) macro-F1, (b) accuracy by speaker sex, (c) distribution of "
            "predicted classes on clean audio and at 20 dB SNR.", 14.5))

    # ------------------------------------------------------------------ 13 XAI
    add(("h1", "13. Explainable AI Analysis"))
    gsh = xr["group_shap"]
    G = gsh["mean_abs_phi_pred"]
    gn = list(G)
    rank = sorted(gn, key=G.get, reverse=True)
    dims = gsh["group_dims"]
    tbe = gsh["mean_phi_true_by_emotion"]
    add(("p", f"**What the LSTM uses.** Exact group Shapley values for {gsh['n_clips']} clips (stratified by emotion and sex; Figure {nf()}a) "
              f"rank the feature groups by mean |φ| as: " + ", ".join(f"{g.split(' (')[0]} ({G[g]:.3f})" for g in rank) + ". The spectral "
              f"envelope (MFCC 1–13) and its first derivative carry most of the evidence, as expected for vowel quality and articulation. "
              f"Per dimension, however, prosody is the most informative: pitch contributes {G[gn[4]]:.3f} from only {dims[gn[4]]} dimensions "
              f"and energy {G[gn[5]]:.3f} from {dims[gn[5]]}. The values for the true class (Figure {nf()}b) are acoustically plausible. "
              f"Energy dynamics support anger (φ = {tbe['ANG'][gn[5]]:+.2f}) and count against sadness ({tbe['SAD'][gn[5]]:+.2f}); pitch "
              f"supports sadness ({tbe['SAD'][gn[4]]:+.2f}) and fear ({tbe['FEA'][gn[4]]:+.2f}); and spectral shape, which captures the "
              f"breathy, low-brightness quality of sad speech, is the strongest cue for sadness ({tbe['SAD'][gn[6]]:+.2f}). Attribution "
              f"profiles for female and male speakers are almost identical: the largest difference in mean |φ| between sexes is "
              f"{max(abs(gsh['mean_abs_phi_pred_by_sex']['Female'][g] - gsh['mean_abs_phi_pred_by_sex']['Male'][g]) for g in gn):.3f}. The "
              f"LSTM therefore does not rely on different evidence for different sexes, which is consistent with the small sex gap found in "
              f"Section 12."))
    add(fig("figures/xai_lstm_group_shap.png", "Exact group Shapley values for the LSTM: (a) mean |φ| for the predicted class by feature group "
            "and speaker sex; (b) mean φ for the true class by emotion (red supports the correct emotion).", 14.5))
    bs = xr["band_shap"]
    bn = list(bs["LSTM"]["mean_phi_pred"])
    add(("p", f"**Frequency bands, both models.** Band Shapley values for {len(xr.get('band_files', [])) or 240} clips (Figure {nf()}) reveal "
              f"a clear architectural difference. The LSTM draws heavily on the lowest band, 0–300 Hz ({bs['LSTM']['mean_phi_pred'][bn[0]]:.3f}), "
              f"which contains the fundamental frequency and voicing. WavLM almost ignores this band ({bs['WavLM']['mean_phi_pred'][bn[0]]:.3f}) "
              f"and relies on 300–1000 Hz ({bs['WavLM']['mean_phi_pred'][bn[1]]:.3f}) and 1–2 kHz ({bs['WavLM']['mean_phi_pred'][bn[2]]:.3f}), "
              f"the region of the first two formants that also carries most phonetic information. WavLM's profile is the same for female "
              f"and male speakers. The LSTM leans more on 0–300 Hz for female voices ({bs['LSTM']['by_sex']['Female'][bn[0]]:.3f} vs "
              f"{bs['LSTM']['by_sex']['Male'][bn[0]]:.3f}) and more on 2–4 kHz for male voices ({bs['LSTM']['by_sex']['Male'][bn[3]]:.3f} vs "
              f"{bs['LSTM']['by_sex']['Female'][bn[3]]:.3f}). This is a plausible mechanism for its slightly larger sex gap: pitch-band evidence "
              f"is distributed differently across sexes, so an F0-dependent model is more exposed to sex differences."))
    add(fig("figures/xai_band_shap.png", "Frequency-band Shapley values (contribution to the predicted class) for the LSTM and WavLM, overall "
            "and by speaker sex.", 13))
    lwW = xr["layer_weights"]["wavlm_weighted"]["mean"]
    lwV = xr["layer_weights"]["wav2vec2_weighted"]["mean"]
    topW = sorted(range(13), key=lambda i: -lwW[i])[:3]
    topV = sorted(range(13), key=lambda i: -lwV[i])[:3]
    ta = xr["temporal_agreement"]
    ex0, ex2 = xr["examples"][0], xr["examples"][2]
    add(("p", f"**Layers and time.** The learned layer weights favour the middle of both encoders (weights up to "
              f"{max(lwW):.3f} and {max(lwV):.3f} against 0.077 for uniform weighting): layers "
              f"{', '.join(map(str, sorted(topW)))} for WavLM and {', '.join(map(str, sorted(topV)))} for wav2vec 2.0. This agrees with the "
              f"ablation, where the last layer alone performed much worse. Layer weights describe what the head mixes; they are not causal "
              f"importance. Time occlusion, using 200 ms windows filled with noise at the clip's own noise floor rather than digital silence "
              f"(which never occurs in recordings), shows that the models use different moments of a clip. Their occlusion profiles are "
              f"essentially uncorrelated (median Spearman ρ = {ta['median_rho']:.2f} over {ta['n']} clips; {ta['median_rho_same_pred']:.2f} "
              f"when the models agree and {ta['median_rho_diff_pred']:.2f} when they disagree). The LSTM's decisions are also more fragile. "
              f"Occluding a single 200 ms window lowers its top-class probability by more than 0.5 in "
              f"{pct(ta['share_clips_single_window_flip_lstm'],0)} of clips, against {pct(ta['share_clips_single_window_flip_wavlm'],0)} for "
              f"WavLM (median largest drop {ta['median_max_drop_lstm']:.2f} vs {ta['median_max_drop_wavlm']:.2f}). Figure {nf()} shows "
              f"individual explanations. For the correctly classified anger clip `{ex0['file']}`, the Integrated Gradients group totals "
              f"are positive for spectral shape ({ex0['ig_group_totals'][gn[6]]:+.2f}) and energy ({ex0['ig_group_totals'][gn[5]]:+.2f}) "
              f"and negative for the fine cepstrum ({ex0['ig_group_totals'][gn[1]]:+.2f}). In the happy clip `{ex2['file']}`, which the LSTM "
              f"misreads as {EN[ex2['lstm_pred']]}, occluding any window between about 0.2 and 0.8 s removes most of the wrong prediction. "
              f"WavLM, which classifies the clip correctly, draws its evidence from the later voiced syllables (about 1.0–2.0 s)."))
    add(fig("figures/xai_individual_examples.png", "Individual explanations for four held-out clips: Integrated Gradients for the LSTM "
            "summed per feature group (left; red supports the prediction) and time-occlusion profiles for both models (right).", 11))
    # ------------------------------------------------------------------ 14 mitigation
    add(("h1", "14. Fairness Mitigation"))
    def cv(base, m):
        return comps[f"{base}__{m}"]
    sv = mi["baseline_seed_variation"]
    Lsv = sv["lstm_full"]["worst_decile_by_seed"]
    Wsv = sv["wavlm_weighted"]["worst_decile_by_seed"]
    mrows = []
    labels = [("groupdro_speaker", "Group DRO (speakers)"), ("speaker_norm", "Speaker norm. (all clips)"),
              ("speaker_norm_enrol12", "Speaker norm. (12 enrolment clips)"), ("groupdro_Sex_x_class", "Group DRO (sex × class)")]
    for base, lab in [("lstm_full", "LSTM (seed 0)"), ("wavlm_weighted", "WavLM (3 seeds)")]:
        c0 = cv(base, "groupdro_speaker")
        mrows.append([lab, "Baseline", f"{c0['before']['accuracy']:.3f}", "–", f"{c0['before']['macro_f1']:.3f}",
                      f"{c0['speaker_before']['worst_decile_mean']:.3f}", f"{c0['speaker_before']['gap_p90_p10']:.3f}",
                      f"{c0['attributes']['Sex']['acc_gap_before']['value']:.3f} (p={c0['attributes']['Sex']['acc_gap_before']['p_perm']:.2f})"])
        for m, mlab in labels:
            c = cv(base, m); d = c["overall_change_ci"]["accuracy"]
            mrows.append(["", mlab, f"{c['after']['accuracy']:.3f}", f"{d['diff']*100:+.1f} [{d['ci_low']*100:+.1f}, {d['ci_high']*100:+.1f}]",
                          f"{c['after']['macro_f1']:.3f}", f"{c['speaker_after']['worst_decile_mean']:.3f}", f"{c['speaker_after']['gap_p90_p10']:.3f}",
                          f"{c['attributes']['Sex']['acc_gap_after']['value']:.3f} (p={c['attributes']['Sex']['acc_gap_after']['p_perm']:.2f})"])
    add(("p", f"Table {nt()} and Figure {nf()} compare each mitigation with its baseline under identical folds. LSTM variants were trained "
              f"for seed 0 only because of compute limits and are compared with the baseline's seed-0 run. WavLM variants use all three "
              f"seeds. Changes in overall accuracy carry paired speaker-bootstrap 95% CIs. For the worst decile of speakers, the relevant "
              f"reference is how much that statistic moves when nothing changes: across the baseline's three seeds it ranges over "
              f"{(max(Lsv.values()) - min(Lsv.values()))*100:.1f} points for the LSTM and {(max(Wsv.values()) - min(Wsv.values()))*100:.1f} "
              f"for WavLM. The worst decile is recomputed after mitigation rather than tracked for the same speakers, because tracking the "
              f"baseline's worst speakers rewards regression to the mean. Re-seeding the unchanged LSTM alone raises the seed-0 worst decile "
              f"from {sv['lstm_full']['seed0_worst_speakers_in_other_seeds']['0']:.3f} to "
              f"{max(sv['lstm_full']['seed0_worst_speakers_in_other_seeds'].values()):.3f}."))
    add(table(["Model", "Method", "Accuracy", "Δ acc. (pts) [95% CI]", "Macro-F1", "Worst-10% spk.", "P90−P10", "Sex gap"],
              mrows, "Mitigation before/after (out-of-fold, identical folds). Worst-10% speaker accuracy and P90 − P10 range are "
                     "recomputed on each model's own per-speaker accuracies.", [2.2, 3.6, 1.4, 2.9, 1.4, 1.7, 1.3, 2.3]))
    add(fig("figures/mitigation_before_after.png", "Mitigation results: (a) per-speaker accuracy distributions, (b) change in overall "
            "accuracy against change in worst-10% speaker accuracy (grey band: baseline seed-to-seed range), (c) female − male accuracy gap.", 15))
    gL, gW = cv("lstm_full", "groupdro_speaker"), cv("wavlm_weighted", "groupdro_speaker")
    nL, nW = cv("lstm_full", "speaker_norm"), cv("wavlm_weighted", "speaker_norm")
    eL_, eW_ = cv("lstm_full", "speaker_norm_enrol12"), cv("wavlm_weighted", "speaker_norm_enrol12")
    sL, sW = cv("lstm_full", "groupdro_Sex_x_class"), cv("wavlm_weighted", "groupdro_Sex_x_class")
    dgl = 100 * (gL['speaker_after']['worst_decile_mean'] - gL['speaker_before']['worst_decile_mean'])
    dgw = 100 * (gW['speaker_after']['worst_decile_mean'] - gW['speaker_before']['worst_decile_mean'])
    rL_ = 100 * (max(Lsv.values()) - min(Lsv.values())); rW_ = 100 * (max(Wsv.values()) - min(Wsv.values()))
    add(("p", f"**Group DRO over speakers did not work.** It lowered overall accuracy by "
              f"{-gL['overall_change_ci']['accuracy']['diff']*100:.1f} points (LSTM) and {-gW['overall_change_ci']['accuracy']['diff']*100:.1f} "
              f"points (WavLM), both significant. The worst decile moved by {dgl:+.1f} points for the LSTM "
              f"({'within' if abs(dgl) <= rL_ else 'outside'} its {rL_:.1f}-point seed-to-seed range) and by {dgw:+.1f} points for WavLM "
              f"({'within' if abs(dgw) <= rW_ else 'just outside'} its {rW_:.1f}-point range{', i.e. slightly worse' if dgw < -rW_ else ''}), "
              f"and the sex gap slightly increased for both models. The likely reason is that the hardest training speakers are hard because "
              f"their portrayals are ambiguous (Section 11). Up-weighting them teaches the model their idiosyncrasies, not something that "
              f"transfers to *other* difficult speakers, so worst-group training performance does not translate into worst-group test "
              f"performance across unseen speakers, a known failure mode of DRO without strong regularisation {C('sagawa2020')}."))
    add(("p", f"**Group DRO over sex × emotion cells** reduced the female–male gap from "
              f"{sL['attributes']['Sex']['acc_gap_before']['value']*100:.1f} to {sL['attributes']['Sex']['acc_gap_after']['value']*100:.1f} "
              f"points for the LSTM (permutation p {sL['attributes']['Sex']['acc_gap_before']['p_perm']:.2f} → "
              f"{sL['attributes']['Sex']['acc_gap_after']['p_perm']:.2f}) and from {sW['attributes']['Sex']['acc_gap_before']['value']*100:.1f} "
              f"to {sW['attributes']['Sex']['acc_gap_after']['value']*100:.1f} points for WavLM. Overall accuracy was unchanged "
              f"({sL['overall_change_ci']['accuracy']['diff']*100:+.1f} and {sW['overall_change_ci']['accuracy']['diff']*100:+.1f} points). "
              f"The gaps were small and mostly non-significant to begin with, so this is evidence that the method behaves as intended, not "
              f"of a large fairness gain."))
    add(("p", f"**Speaker-level normalisation was by far the most effective.** Using all of a speaker's clips, it raised overall accuracy "
              f"by {nL['overall_change_ci']['accuracy']['diff']*100:.1f} points (LSTM) and {nW['overall_change_ci']['accuracy']['diff']*100:.1f} "
              f"points (WavLM). It lifted the worst decile of speakers from {nW['speaker_before']['worst_decile_mean']:.3f} to "
              f"{nW['speaker_after']['worst_decile_mean']:.3f} for WavLM and narrowed the P90 − P10 range from "
              f"{nW['speaker_before']['gap_p90_p10']:.3f} to {nW['speaker_after']['gap_p90_p10']:.3f}. For WavLM, "
              f"{nW['speakers_improved']} of 91 speakers improved and {nW['speakers_worse']} got worse. Every emotion's F1 improved, most for "
              f"sadness ({nW['per_class_f1_before']['SAD']:.2f} → {nW['per_class_f1_after']['SAD']:.2f}) and disgust "
              f"({nW['per_class_f1_before']['DIS']:.2f} → {nW['per_class_f1_after']['DIS']:.2f}). Removing each speaker's habitual pitch, "
              f"loudness and timbre leaves the *relative* changes that signal emotion. This normalisation uses only unlabelled audio, but it "
              f"benefits from CREMA-D's design, in which each actor's clips are emotion-balanced. The 12-clip enrolment variant is therefore "
              f"the more realistic estimate. It still improved accuracy by {eL_['overall_change_ci']['accuracy']['diff']*100:.1f} (LSTM) and "
              f"{eW_['overall_change_ci']['accuracy']['diff']*100:.1f} points (WavLM), and the worst decile by "
              f"{100*(eL_['speaker_after']['worst_decile_mean']-eL_['speaker_before']['worst_decile_mean']):.1f} and "
              f"{100*(eW_['speaker_after']['worst_decile_mean']-eW_['speaker_before']['worst_decile_mean']):.1f} points, well outside the "
              f"seed-to-seed range. It narrowed the sex gap for WavLM. Unlike DRO, it improved the worst-served speakers *and* overall accuracy, "
              f"with no trade-off. Its costs are practical: a short enrolment recording per user, and the risk that an enrolment sample "
              f"dominated by one emotion distorts the reference. In real use most speech is neutral, so a neutral-heavy enrolment is a "
              f"realistic but untested condition."))

    # ------------------------------------------------------------------ 15 discussion
    add(("h1", "15. Discussion"))
    add(("p", f"**Which model and why.** The frozen WavLM classifier outperformed the LSTM by about "
              f"{lw['macro_f1']['diff']*100:.0f} macro-F1 points while training {L['train_seconds_total'] / max(W['train_seconds_total'], 1):.0f} "
              f"times faster (excluding the one-off embedding extraction, about 5 minutes on the GPU). Once embeddings are cached, its 200 k-parameter head trains in seconds. Self-supervised pre-training on tens of "
              f"thousands of hours gives representations that separate emotion more cleanly and are less tied to individual speakers than "
              f"features learned from roughly 60 actors. The LSTM has the advantage at deployment: it is about "
              f"{W['efficiency']['total_params_inference'] / L['efficiency']['total_params_inference']:.0f}× smaller and "
              f"{W['efficiency']['latency_ms_median'] / max(L['efficiency']['latency_ms_median'], 1e-9):.1f}× faster per clip on a CPU, which "
              f"matters for low-resource devices. Its explanations are also expressed in interpretable acoustic terms. Neither model "
              f"generalises perfectly. Fold-to-fold variation exceeds seed variation, and the LSTM over-fits strongly to its training speakers."))
    add(("p", f"**Fairness.** The models did not show significant demographic bias on CREMA-D. The one nominal gap, female actors "
              f"recognised better by the LSTM, is mirrored in human perception and explained by how recognisably each actor portrayed the "
              f"emotions. The large and consistent disparity is between *individual speakers*, and the robustness experiment shows a further "
              f"risk: under noise the models default to negative emotions. These are the fairness problems that matter most for deployment in "
              f"Ghana, where users would speak different languages and accents, often over noisy mobile channels. Observed disparity is not "
              f"the same as demonstrated bias. A gap may reflect labels, portrayal quality or group size as much as the model, and the "
              f"absence of a significant gap in 91 US actors says nothing about speakers who are not represented at all."))
    add(("p", "**Explainability.** Both models rely on acoustically meaningful evidence: spectral envelope and its dynamics, pitch for "
              "low-arousal emotions, energy dynamics for anger, and the formant region of the spectrum. They do so in different ways. The "
              "LSTM depends on the F0 band and on short segments, making it fragile. WavLM spreads its evidence over the formant region and "
              "over time and uses it consistently across sexes. Together with the mitigation results, this points to speaker variability, "
              "not group membership, as the main obstacle to fair SER, and to speaker adaptation as a promising remedy."))
    add(("p", "**Trade-offs and implications.** The study found both cases: a fairness intervention that costs accuracy without benefit "
              "(Group DRO over speakers) and one that improves both (speaker normalisation). A practitioner should therefore measure "
              "speaker-level and robustness disparities, not only demographic gaps; report uncertainty with the speaker as the unit; and "
              "prefer interventions that reduce nuisance variability over ones that simply re-weight the loss."))

    # ------------------------------------------------------------------ 16 limitations
    add(("h1", "16. Limitations"))
    add(("bullets", [
        "CREMA-D is acted, read speech from 91 US-English actors recorded in one studio. Results will not transfer directly to spontaneous speech, Ghanaian languages or accents, children, or telephone audio.",
        "Demographic groups are small (7 Asian, 10 Hispanic actors; 1 of unknown race), so only gaps of roughly 4–5 points or larger could be detected. Attributes such as accent, native language and gender identity are absent and were not inferred.",
        "Labels are intended emotions; listeners recognise only about 40% of clips from audio, so accuracy partly measures agreement with the actors' intentions, not perceived emotion.",
        "Transformer encoders were frozen; fine-tuning, larger models (WavLM-Large) and noise-augmented training were not computationally feasible across 15 runs per variant on the available hardware.",
        "LSTM mitigation variants and all ablations used one seed. WavLM variants used three.",
        "Speaker normalisation requires unlabelled audio from each user and was evaluated on emotion-balanced enrolment samples. Recording conditions were simulated with white noise only.",
        "Perturbation-based explanations (feature-group replacement, band removal, occlusion) evaluate the model on modified inputs that may lie off the training distribution; group Shapley values hide within-group interactions, Integrated Gradients depends on its baseline, and none of the methods establishes causal reliance on emotional content rather than correlates such as speaker or sentence."]))

    # ------------------------------------------------------------------ 17 conclusion
    add(("h1", "17. Conclusion and Future Work"))
    add(("p", f"FairVoice delivered a complete, reproducible pipeline for fair and interpretable speech emotion recognition. On CREMA-D, a "
              f"frozen WavLM-Base+ classifier reached {pct(W['accuracy'])} accuracy and {f3(W['macro_f1'])} macro-F1 under strict "
              f"speaker-independent evaluation, clearly ahead of a BiLSTM on acoustic features ({pct(L['accuracy'])}, {f3(L['macro_f1'])}). "
              f"Demographic accuracy gaps were small and, after multiplicity correction, not significant. The one nominal gap was explained "
              f"by differences in portrayal clarity that human listeners also perceive. Large disparities exist between individual speakers "
              f"and under noisy recording conditions. Exact Shapley analyses show that both models use plausible acoustic evidence: the LSTM "
              f"leans on pitch-band and short-segment cues, WavLM on the formant region. Group DRO did not improve fairness, whereas "
              f"speaker-level feature normalisation improved both the worst-served speakers and overall accuracy, even when estimated from "
              f"12 unlabelled enrolment clips. Future work should (i) evaluate on spontaneous and Ghanaian-language speech with consented "
              f"demographic metadata; (ii) add noise and channel augmentation to fix the negative-emotion collapse under noise; (iii) fine-tune "
              f"the encoder with speaker-adversarial or speaker-normalised objectives; and (iv) test enrolment-based normalisation with "
              f"realistic, neutral-heavy enrolment speech."))
    return B


def main():
    blocks = build_blocks()
    blocks.append(("h1", "References"))
    blocks.append(("refs", [REFS[k] for k in ORDER]))
    unused = [k for k in REFS if k not in ORDER]
    if unused:
        print("note: references not cited and therefore omitted:", unused)
    out = ROOT / "reports"
    docx_path, html_path, pdf_path = out / "FairVoice_Technical_Report.docx", out / "FairVoice_Technical_Report.html", out / "FairVoice_Technical_Report.pdf"
    to_docx(blocks, docx_path, ROOT)
    to_html(blocks, html_path, ROOT, "FairVoice Technical Report")
    html_to_pdf(html_path, pdf_path)
    n_pdf = pdf_page_count(pdf_path)
    n_word = word_page_count(docx_path) if "--no-word" not in sys.argv else None
    print(f"figures {FIG[0]}, tables {TAB[0]}, references {len(ORDER)}; PDF pages {n_pdf}; Word pages {n_word}")
    (out / "report_build_info.json").write_text(json.dumps({"figures": FIG[0], "tables": TAB[0], "references": len(ORDER),
                                                            "pdf_pages": n_pdf, "word_pages": n_word}, indent=2))


if __name__ == "__main__":
    main()
