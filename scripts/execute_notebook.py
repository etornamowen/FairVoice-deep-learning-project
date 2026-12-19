#!/usr/bin/env python
"""Regenerate and execute the research notebook in place (fails loudly on any cell error)."""
import subprocess
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
subprocess.run([sys.executable, str(ROOT / "scripts" / "build_notebook.py")], check=True)
nb_path = ROOT / "notebooks" / "FairVoice_Research.ipynb"
nb = nbformat.read(nb_path, as_version=4)
# make sure a kernel pointing at this interpreter exists
subprocess.run([sys.executable, "-m", "ipykernel", "install", "--user", "--name", "fairvoice",
                "--display-name", "FairVoice (Python 3.11)"], check=True, capture_output=True)
NotebookClient(nb, timeout=3600, kernel_name="fairvoice", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbformat.write(nb, nb_path)
errors = [c for c in nb.cells if c.cell_type == "code" and any(o.get("output_type") == "error" for o in c.get("outputs", []))]
print(f"executed {sum(c.cell_type == 'code' for c in nb.cells)} code cells, {len(errors)} errors")
sys.exit(1 if errors else 0)
