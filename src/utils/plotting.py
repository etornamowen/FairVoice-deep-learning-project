"""Consistent figure style for all static report figures (light background, print-friendly)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.utils.common import path  # noqa: E402

# validated categorical palette, used in fixed slot order (never cycled by rank)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_CMAP = "Blues"          # sequential: one hue, light -> dark
DIV_CMAP = "RdBu_r"         # diverging: two hues around a neutral midpoint

MODEL_COLORS = {"LSTM": SERIES[0], "WavLM": SERIES[1], "wav2vec2": SERIES[2]}


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9,
        "font.family": "DejaVu Sans", "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": "#b3b3b3",
        "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2.0,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES), "figure.facecolor": "white",
        "axes.facecolor": "white", "text.color": TEXT,
    })


def save(fig, name: str):
    out = path("figures", name)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


setup()
