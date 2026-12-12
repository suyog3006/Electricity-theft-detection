"""Shared figure style so every chart in the project reads as one system.

Colour follows the entity: normal customers are always slot-1 blue, theft-labelled
customers are always slot-2 orange. Additional model series use the next slots in
fixed order (never cycled).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"

NORMAL = "#257de0"   # slot 1 blue
THEFT = "#f47230"    # slot 2 orange
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
CLASS_COLORS = {0: NORMAL, 1: THEFT}
CLASS_NAMES = {0: "Normal", 1: "Theft-labelled"}


def apply_style() -> None:
    mpl.rcParams.update({
        "figure.figsize": (8, 4.2), "figure.dpi": 90, "savefig.dpi": 150,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": NEUTRAL, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.titlesize": 12, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "axes.labelsize": 10, "axes.labelcolor": TEXT2,
        "text.color": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "legend.frameon": False, "lines.linewidth": 2.0, "lines.markersize": 6,
        "axes.prop_cycle": mpl.cycler(color=SERIES), "font.family": "sans-serif",
    })


def savefig(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    return path


apply_style()
