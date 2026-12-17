"""Shared paths, palette, type and save helper for the supplementary figures.

Teal for the neutral profile, wine for the communication preference, indigo for differences, slate for intervals.
Every figure is designed at 6.5 in. The figures use CMU Serif: set CMU_SERIF to the path of cmunrm.ttf, or install
the font where matplotlib finds it; without it they fall back to matplotlib's serif font.
"""
import os
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

REPO = Path(__file__).resolve().parents[2]
RANDOMIZED = REPO / "randomized_experiment" / "results" / "tables"
PHYSICIANS = REPO / "physician_comparison" / "results" / "tables"
JUDGES = REPO / "model_experiment" / "judges"
QUESTIONNAIRE = REPO / "randomized_experiment" / "materials" / "questionnaire.json"
FIGURES = REPO / "supplementary_figures" / "figures"

INK = "#1E1E1E"
TEAL = "#3E6C7B"      # neutral profile
WINE = "#7E364A"      # communication preference
INDIGO = "#2C3256"    # differences
CI = "#687789"        # interval lines
SLATE = "#7E8C8D"
SOFT = "#EEF1F2"      # header strips
ZERO = "#CAD4D5"      # reference line at zero
BAR = "#B9C4C7"       # neutral grey bars
W = 6.5


def setup():
    family = "serif"
    for path in (os.environ.get("CMU_SERIF", ""), str(Path.home() / "Library" / "Fonts" / "cmunrm.ttf")):
        if path and Path(path).exists():
            font_manager.fontManager.addfont(path)
            family = "CMU Serif"
            break
    else:
        if any(f.name == "CMU Serif" for f in font_manager.fontManager.ttflist):
            family = "CMU Serif"
    plt.rcParams.update({
        "font.family": family, "font.size": 10, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.unicode_minus": False, "axes.grid": False, "axes.facecolor": "none",
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
        "legend.frameon": False, "path.simplify": False, "mathtext.default": "regular",
        "pdf.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "memory-nmed-supp",
    })


def strip(ax):
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)


def half_up(v, nd):
    """Round once, half up, from full precision."""
    return float(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def save(fig, stem):
    """Write a vector PDF and a 300 dpi PNG without dates in the metadata."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    pdf, png = FIGURES / f"{stem}.pdf", FIGURES / f"{stem}.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
    fig.savefig(png, dpi=300, metadata={"Software": None})
    plt.close(fig)
    print("wrote", pdf.relative_to(REPO), png.relative_to(REPO))
