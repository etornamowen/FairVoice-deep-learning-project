#!/usr/bin/env python
"""FairVoice single-command pipeline.

    python run_pipeline.py                      # run every stage (cached stages are reused)
    python run_pipeline.py --stages fairness explain
    python run_pipeline.py --force              # recompute everything (re-trains all models)
    python run_pipeline.py --with-report        # also rebuild notebook + Word/PDF report

Stages: data, eda, features, embeddings, train_lstm, train_transformer, evaluate, errors,
fairness, explain, mitigate, robustness, summary
"""
import argparse
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def check_dependencies():
    missing = []
    for mod in ["numpy", "pandas", "torch", "transformers", "librosa", "soundfile", "sklearn", "scipy",
                "statsmodels", "shap", "matplotlib", "yaml"]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        sys.exit(f"Missing Python packages: {missing}. Install with: pip install -r requirements.txt")


def main():
    check_dependencies()
    from src.pipeline import STAGES, run
    from src.utils.common import get_logger, load_config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    ap.add_argument("--stages", nargs="*", choices=list(STAGES), help="subset of stages (default: all, in order)")
    ap.add_argument("--force", action="store_true", help="ignore caches and recompute")
    ap.add_argument("--with-report", action="store_true", help="also execute the notebook and build the report")
    a = ap.parse_args()
    log = get_logger()
    cfg = load_config(a.config)
    stages = [s for s in STAGES if s in a.stages] if a.stages else None
    try:
        run(cfg, stages, force=a.force)
    except Exception:
        log.error("pipeline failed:\n%s", traceback.format_exc())
        sys.exit(1)
    if a.with_report:
        for cmd in [[sys.executable, "scripts/execute_notebook.py"], [sys.executable, "reports/build_report.py"]]:
            log.info("running %s", " ".join(cmd))
            r = subprocess.run(cmd, cwd=ROOT)
            if r.returncode:
                log.error("%s failed with exit code %d", cmd[1], r.returncode)
                sys.exit(r.returncode)
    log.info("pipeline complete")


if __name__ == "__main__":
    main()
