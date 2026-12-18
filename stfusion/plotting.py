"""Matplotlib helpers with one consistent style for every paper figure.

Colour rules: the highlighted model (SwinTextureNet by default) uses the accent
blue; every other model is neutral gray, so the figures stay readable with 9+
models and in gray-scale print. Model identity is always given by text labels,
never by colour alone. Error maps use a single-hue sequential ramp.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ACCENT = "#257de0"      # highlighted model / train curve
SECOND = "#f47230"      # second series (val curve)
NEUTRAL = "#8c8c8c"     # other models
LIGHT = "#c8c8c8"       # bicubic / reference baselines
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
ERROR_CMAP = LinearSegmentedColormap.from_list("err_blue", ["#ffffff", "#9cc3f0", ACCENT, "#0b3a73"])


def set_style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
        "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2,
        "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


def color_for(name, highlight):
    if name == highlight:
        return ACCENT
    if name in ("Bicubic", "HR"):
        return LIGHT
    return NEUTRAL


def save(fig, path_no_ext, formats=("png", "pdf"), **kw):
    os.makedirs(os.path.dirname(path_no_ext), exist_ok=True)
    for ext in formats:
        fig.savefig(f"{path_no_ext}.{ext}", **kw)
    plt.close(fig)


def display_window(hr, lo=0.5, hi=99.5):
    """Shared intensity window for every panel of a comparison (taken from the HR slice)."""
    a, b = np.percentile(hr, [lo, hi])
    return float(a), float(b if b > a else a + 1e-6)
