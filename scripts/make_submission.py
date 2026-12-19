#!/usr/bin/env python
"""Assemble submission/FairVoice_AI4128_Final_Submission.zip from the committed repository.

Contents: the committed project tree (git archive of HEAD), its commit history log,
the Word and PDF reports at the top level, and an inventory with file sizes and SHA-256 sums."""
import hashlib
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "FairVoice_AI4128_Final_Submission"
out = ROOT / "submission"
stage = out / NAME
if stage.exists():
    shutil.rmtree(stage)
stage.mkdir(parents=True)
dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
if dirty:
    raise SystemExit("commit your changes first:\n" + dirty)
tar = out / "repo.tar"
subprocess.run(["git", "archive", "--format=tar", "--prefix=FairVoice/", "-o", str(tar), "HEAD"], cwd=ROOT, check=True)
shutil.unpack_archive(tar, stage); tar.unlink()
# snapshot of HEAD plus its history log (a git bundle would duplicate ~180 MB of checkpoints)
log = subprocess.run(["git", "log", "--stat", "--date=iso"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
(stage / "GIT_HISTORY.txt").write_text(f"Repository snapshot of commit {head}\n\n{log}")
for f in ["FairVoice_Technical_Report.docx", "FairVoice_Technical_Report.pdf"]:
    shutil.copy(ROOT / "reports" / f, stage / f)
(stage / "START_HERE.md").write_text(
    "# FairVoice – AI4128 final submission (Owen Dzeni Tutu, Roll No. 10022300202)\n\n"
    "* `FairVoice_Technical_Report.pdf` / `.docx` – the technical report.\n"
    "* `FairVoice/` – complete project (code, config, notebook, checkpoints, results, figures). Start with `FairVoice/README.md`;\n"
    "  the requirement-by-requirement audit is `FairVoice/REQUIREMENTS_AUDIT.md`.\n"
    "* `FairVoice/notebooks/FairVoice_Research.ipynb` – executed research notebook.\n"
    "* GitHub repository: https://github.com/etornamowen/FairVoice-deep-learning-project\n"
    "* `GIT_HISTORY.txt` – commit history of the repository; `FairVoice/` is the snapshot of its latest commit\n"
    "  (initialise it as a repository with `git init && git add -A && git commit -m snapshot` if needed).\n"
    "* Reproduce everything: `cd FairVoice && pip install -r requirements.txt && python run_pipeline.py --with-report`.\n"
    "  The CREMA-D audio (ODbL) and pretrained encoders are downloaded automatically; they are not redistributed here.\n")
rows = []
for p in sorted(stage.rglob("*")):
    if p.is_file():
        rows.append((str(p.relative_to(stage)), p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()[:16]))
inv = ["# Submission inventory", "", f"{len(rows)} files, {sum(r[1] for r in rows) / 1e6:.1f} MB uncompressed.", "",
       "| File | Bytes | SHA-256 (first 16) |", "|---|---:|---|"] + [f"| {a} | {b:,} | {c} |" for a, b, c in rows]
(stage / "SUBMISSION_INVENTORY.md").write_text("\n".join(inv) + "\n")
zpath = out / f"{NAME}.zip"
if zpath.exists():
    zpath.unlink()
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for p in sorted(stage.rglob("*")):
        if p.is_file():
            z.write(p, Path(NAME) / p.relative_to(stage))
print(f"wrote {zpath} ({zpath.stat().st_size / 1e6:.1f} MB, {len(rows) + 1} files)")
