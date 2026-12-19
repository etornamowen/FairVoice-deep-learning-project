# FairVoice – requirements audit (AI4128 Option 2)

Every item below was implemented **and executed**; evidence points to files in this repository. Numbers come from
`results/summary.json`. The official examination paper and the lecturer's starter repository were not available in the
working environment; the six mandatory requirements were taken from the project brief supplied with the task.

## Six mandatory requirements

| # | Requirement | Implementation | Evidence |
|---|---|---|---|
| 1 | Open-source SER dataset; data, labels and splits described | CREMA-D (ODbL), 7,441 clips, 91 actors, 6 emotions; 5-fold speaker-independent CV stratified by sex × race | `src/data/crema_d.py`, `data/processed/split_report.json`, report §5, notebook §2 |
| 2 | At least two models (LSTM on acoustic features; transformer-embedding classifier) | BiLSTM on 127-d features; frozen WavLM-Base+ and wav2vec 2.0 Base with layer-weighted heads; 3 seeds × 5 folds each | `src/models/architectures.py`, `checkpoints/`, report §8–10 |
| 3 | Accuracy, macro-F1 and error analysis | LSTM acc 0.585 / F1 0.584; WavLM 0.726 / 0.727; precision, recall, confusion matrices, per-class, ablations; errors vs intensity, human agreement, speakers, examples | `results/metrics/model_metrics.json`, `results/metrics/error_analysis.json`, report §10–11 |
| 4 | Group-wise performance and potential bias | sex, age, race, ethnicity with speaker-bootstrap CIs and permutation tests; clustered regression; individual speakers; recording conditions (noise); classes; unavailable attributes stated explicitly | `results/metrics/fairness_baseline.json`, `results/metrics/robustness.json`, report §12 |
| 5 | At least one XAI method, interpreted | exact group SHAP (verified vs KernelSHAP), band SHAP for both models, Integrated Gradients, occlusion, layer weights | `src/explainability/`, `results/metrics/explainability.json`, report §13 |
| 6 | At least one mitigation with before/after results | Group DRO (speakers), Group DRO (sex × class), speaker normalisation (all clips / 12 enrolment clips), same folds and seeds | `results/metrics/mitigation.json`, `results/tables/mitigation_before_after.csv`, report §14 |

## Deliverables

| Deliverable | Status | Evidence |
|---|---|---|
| Single-command pipeline | `python run_pipeline.py` executed end-to-end (all 13 stages) and `--with-report` executed successfully | `results/experiment_logs/final_pipeline_run.log` |
| Jupyter notebook | executed from a fresh kernel, 21 code cells, 0 errors; re-runs fold-0 inference and matches saved predictions exactly | `notebooks/FairVoice_Research.ipynb` |
| Technical report, Word + PDF | 15 PDF pages / 14 Word pages (Word page count from Microsoft Word); 12 figures, 6 tables, 32 references checked against publisher/DBLP/ISCA/arXiv records | `reports/FairVoice_Technical_Report.docx`, `.pdf` |
| README / requirements | full reproduction instructions; pinned dependencies | `README.md`, `requirements.txt` |
| Unit tests | 7 tests pass (Shapley maths, masked BiLSTM = packed BiLSTM, reweighing, metrics, speaker leakage) | `tests/test_core.py` |
| Experiment registry | E1–E7 plus ablations | `results/experiments.md` |

## Honest limitations of the execution

* The full `--force` retraining path was not re-run in one go after development (about 4–5 h); every stage was run for real
  during development and the final single-command run reused those cached artefacts.
* LSTM mitigation variants and ablations used one seed; transformer encoders were frozen (not fine-tuned).
* The DOCX was not converted by Word to PDF (Word's AppleScript export failed on this machine); the PDF is rendered by
  headless Chrome from the same content model, and Word's own page count of the DOCX is recorded above.
