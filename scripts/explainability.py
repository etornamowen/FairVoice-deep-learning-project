#!/usr/bin/env python
"""Run the 'explain' stage(s) of the FairVoice pipeline. Extra args are passed through (e.g. --force)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.exit(subprocess.call([sys.executable, str(ROOT / "run_pipeline.py"), "--stages", *"explain".split(), *sys.argv[1:]]))
