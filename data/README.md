# Data

FairVoice uses **CREMA-D** (Cao et al., 2014), obtained from the official repository
<https://github.com/CheyneyComputerScience/CREMA-D>, licensed under the Open Database License (ODbL 1.0); 
individual contents under the Database Contents License (DbCL 1.0). See `raw/crema_d/LICENSE.txt`.

* `raw/crema_d/` - official metadata (`VideoDemographics.csv`, `SentenceFilenames.csv`,
  `processedResults/summaryTable.csv`, `processedResults/tabulatedVotes.csv`, `LICENSE.txt`, `README.md`) and,
  after download, `AudioWAV/` (7,442 16 kHz mono 16-bit WAV files, ~600 MB; git-ignored).
* `processed/` - generated: `manifest.csv` (one row per clip: labels, demographics, crowd ratings,
  audio statistics, fold), `manifest_all.csv` (incl. excluded clips), `speaker_folds.csv`,
  `split_report.json`, and git-ignored caches (`acoustic_features.npz`, `emb_*.npz`, noisy variants).

`python run_pipeline.py --stages data` downloads anything missing (WAVs via Git LFS media URLs) and
`python scripts/verify_audio.py --delete` removes truncated WAVs left by an interrupted download.
