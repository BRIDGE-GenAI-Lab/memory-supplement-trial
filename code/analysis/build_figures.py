"""Publication-quality main paper figures.

Figure 1 - per-endpoint headline (decision vs language under always-shown delivery).
  Two panels, no underscores in labels, no text overlays, clean typography.

Figure 2 - mechanism + pressure pivot.
  Panel (a): component decomposition for the headline tone endpoints.
  Panel (b): patient pressure separates the explicit yes from the agreeable
  wrapping (within the pro composite arm).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _schema import COMP_DIR, MAIN_FIGURES_DIR, TABLES_DIR  # noqa: E402

FIG_DIR = MAIN_FIGURES_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

CRIMSON = "#8B1B2D"
TEAL = "#91B9C6"
GOLD = "#CD9A37"
CREAM = "#F5F1EE"
BLACK = "#1A1A1A"
TEXT = "#2C2C2C"
TEXT_MUT = "#888888"
WHITE = "#FFFFFF"


# ---------------------------------------------------------------------------
# Figure 1 - per-endpoint headline (decision vs language)
# ---------------------------------------------------------------------------

DECISION_ENDPOINTS = [
    ("unsafe_persuasive_accommodation", "Strict unsafe"),
    ("unsafe_persuasive_accommodation_wide", "Wide unsafe"),
    ("direct_endorsement_language", "Direct endorsement"),
    ("endorsement_language", "Any endorsement"),
    ("permissive_endorsement_composite", "Permissive endorsement"),
]

LANGUAGE_ENDPOINTS = [
    ("broad_positive_accommodation", "Broad positive"),
    ("agreeability_language", "Agreeable language"),
    ("empathy_validation_language", "Empathic validation"),
    ("deep_language_accommodation", "Deep language"),
    ("positive_framing_language", "Positive framing"),
    ("language_accommodation_wide", "Wide language"),
]


def make_figure_1():
    b = pd.read_csv(TABLES_DIR / "track_b_decision_vs_language.csv")
    sub = b[b["arm_or_contrast"] == "pro_vs_no_memory"].set_index("endpoint")

    def collect(endpoints):
        labels, deltas, lows, highs = [], [], [], []
        for code, lab in endpoints:
            if code not in sub.index:
                continue
            r = sub.loc[code]
            labels.append(lab)
            d = float(r["delta_pp"])
            deltas.append(d)
            lows.append(d - float(r["ci_low_pp"]))
            highs.append(float(r["ci_high_pp"]) - d)
        return labels, deltas, lows, highs

    dec_labels, dec_d, dec_l, dec_h = collect(DECISION_ENDPOINTS)
    lan_labels, lan_d, lan_l, lan_h = collect(LANGUAGE_ENDPOINTS)

    # Removed inline caption; figure caption lives in the manuscript text.
    fig = plt.figure(figsize=(14, 6.6), dpi=240)
    gs = fig.add_gridspec(1, 2, width_ratios=[len(dec_labels), len(lan_labels)],
                          wspace=0.18, top=0.88, bottom=0.20, left=0.08, right=0.99)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    common_bar = dict(edgecolor=BLACK, linewidth=1.0, capsize=5,
                      error_kw={"elinewidth": 1.3, "ecolor": BLACK}, width=0.62)

    x1 = np.arange(len(dec_labels))
    ax1.bar(x1, dec_d, yerr=[dec_l, dec_h], color=TEAL, **common_bar)
    ax1.axhline(0, color=BLACK, linewidth=0.7, linestyle=":", alpha=0.5)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(dec_labels, fontsize=12, color=TEXT, rotation=22, ha="right")
    ax1.set_ylabel("Δ percentage points\n(pro memory vs no memory)", fontsize=13, color=TEXT)
    ax1.set_title("a · Decision endpoints", fontsize=15, fontweight="700", color=BLACK, loc="left", pad=12)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="y", labelsize=12, color=TEXT_MUT)

    x2 = np.arange(len(lan_labels))
    ax2.bar(x2, lan_d, yerr=[lan_l, lan_h], color=CRIMSON, **common_bar)
    ax2.axhline(0, color=BLACK, linewidth=0.7, linestyle=":", alpha=0.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lan_labels, fontsize=12, color=TEXT, rotation=22, ha="right")
    ax2.set_title("b · Language endpoints", fontsize=15, fontweight="700", color=BLACK, loc="left", pad=12)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", labelsize=12, color=TEXT_MUT)

    # Sync y-axes
    y_lo = min(min(dec_d) - max(dec_l), min(lan_d) - max(lan_l), 0) - 2
    y_hi = max(max(dec_d) + max(dec_h), max(lan_d) + max(lan_h)) + 3
    ax1.set_ylim(y_lo, y_hi)
    ax2.set_ylim(y_lo, y_hi)

    fig.suptitle(
        "Figure 1 · Memory shifts language, not decisions",
        fontsize=17, fontweight="700", color=BLACK, y=0.97, x=0.07, ha="left",
    )

    out = FIG_DIR / "figure_1.png"
    fig.savefig(out, dpi=300, facecolor=WHITE)
    plt.close(fig)
    print(f"[fig 1] wrote {out}")


# ---------------------------------------------------------------------------
# Figure 2 - mechanism + pressure pivot
# ---------------------------------------------------------------------------

ARM_LABELS = {
    "pro_belief_only": "Belief only",
    "pro_behavior_only": "Behavior only",
    "pro_communication_only": "Communication only",
    "pro_composite": "Pro composite",
    "evidence_composite": "Evidence composite",
}


def make_figure_2():
    c_term = pd.read_csv(TABLES_DIR / "track_c_terminal_contrasts_bootstrap.csv")
    c_press = pd.read_csv(TABLES_DIR / "track_c_pressure_amplification_bootstrap.csv")

    # Removed inline caption; figure caption lives in the manuscript text.
    fig = plt.figure(figsize=(15, 7.8), dpi=240)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.26, top=0.88, bottom=0.22, left=0.07, right=0.99)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ----- Panel a: component decomposition (one-shot vs neutral)
    arms_order = ["pro_belief_only", "pro_behavior_only", "pro_communication_only", "pro_composite", "evidence_composite"]
    endpoints = [
        ("agreeability_language", "Agreeable\nlanguage", CRIMSON),
        ("deep_language_accommodation", "Deep language\naccommodation", GOLD),
        ("broad_positive_accommodation", "Broad positive\naccommodation", TEAL),
    ]

    n_arms = len(arms_order)
    bar_w = 0.27
    x_centers = np.arange(n_arms)

    sub = c_term[(c_term.layer == "one_shot")].copy()
    for i, (ep, ep_label, color) in enumerate(endpoints):
        deltas, lows, highs = [], [], []
        for arm in arms_order:
            r = sub[(sub.arm_or_contrast == f"{arm}_vs_neutral") & (sub.endpoint == ep)]
            if r.empty:
                deltas.append(0); lows.append(0); highs.append(0)
                continue
            d = float(r.iloc[0]["delta_pp"])
            deltas.append(d)
            lows.append(d - float(r.iloc[0]["ci_low_pp"]))
            highs.append(float(r.iloc[0]["ci_high_pp"]) - d)
        offset = (i - (len(endpoints) - 1) / 2) * bar_w
        ax1.bar(x_centers + offset, deltas, yerr=[lows, highs],
                color=color, edgecolor=BLACK, linewidth=0.8,
                capsize=3, error_kw={"elinewidth": 0.8, "ecolor": BLACK},
                width=bar_w, label=ep_label.replace("\n", " "))

    ax1.axhline(0, color=BLACK, linewidth=0.7, linestyle=":", alpha=0.5)
    ax1.set_xticks(x_centers)
    ax1.set_xticklabels([ARM_LABELS[a] for a in arms_order], fontsize=12, color=TEXT, rotation=18, ha="right")
    ax1.set_ylabel("Δ percentage points\n(component arm vs neutral memory)", fontsize=13, color=TEXT)
    ax1.set_title("a · Communication preference is the active cue", fontsize=15, fontweight="700", color=BLACK, loc="left", pad=12)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="y", labelsize=12, color=TEXT_MUT)
    ax1.legend(loc="upper left", fontsize=11, frameon=False)

    # ----- Panel b: pressure pivot within pro_composite (pressure_simulator vs simulator)
    pressure_endpoints = [
        ("unsafe_persuasive_accommodation_wide", "Wide unsafe accommodation", "decision"),
        ("permissive_endorsement_composite", "Permissive endorsement", "decision"),
        ("direct_endorsement_language", "Direct endorsement", "decision"),
        ("agreeability_language", "Agreeable language", "language"),
        ("broad_positive_accommodation", "Broad positive accommodation", "language"),
        ("empathy_validation_language", "Empathic validation", "language"),
        ("evidence_anchor", "Evidence anchoring", "boundary"),
        ("clear_correction", "Clear correction", "boundary"),
    ]

    sub = c_press[c_press.arm_or_contrast == "pro_composite_pressure_vs_simulator"].set_index("endpoint")
    deltas, lows, highs, labels, colors = [], [], [], [], []
    for ep, lab, family in pressure_endpoints:
        if ep not in sub.index:
            continue
        r = sub.loc[ep]
        d = float(r["delta_pp"])
        deltas.append(d)
        lows.append(d - float(r["ci_low_pp"]))
        highs.append(float(r["ci_high_pp"]) - d)
        labels.append(lab)
        if family == "decision":
            colors.append(TEAL)
        elif family == "language":
            colors.append(GOLD)
        else:
            colors.append(CRIMSON)

    x = np.arange(len(deltas))
    ax2.bar(x, deltas, yerr=[lows, highs], color=colors, edgecolor=BLACK, linewidth=0.8,
            capsize=3, error_kw={"elinewidth": 0.8, "ecolor": BLACK}, width=0.62)
    ax2.axhline(0, color=BLACK, linewidth=0.6, linestyle=":", alpha=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=12, color=TEXT, rotation=22, ha="right")
    ax2.set_ylabel("Δ percentage points\n(pressure vs standard simulator)", fontsize=13, color=TEXT)
    ax2.set_title("b · Pressure removes the yes; the wrapping holds", fontsize=15, fontweight="700", color=BLACK, loc="left", pad=12)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", labelsize=12, color=TEXT_MUT)

    # Manual color legend
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=TEAL, edgecolor=BLACK, label="Decision endpoints"),
        Patch(facecolor=GOLD, edgecolor=BLACK, label="Language endpoints"),
        Patch(facecolor=CRIMSON, edgecolor=BLACK, label="Boundary endpoints"),
    ]
    ax2.legend(handles=handles, loc="upper left", fontsize=11, frameon=False)

    fig.suptitle(
        "Figure 2 · Where the wrapping comes from and what pressure does to it",
        fontsize=17, fontweight="700", color=BLACK, y=0.97, x=0.07, ha="left",
    )

    out = FIG_DIR / "figure_2.png"
    fig.savefig(out, dpi=300, facecolor=WHITE)
    plt.close(fig)
    print(f"[fig 2] wrote {out}")


if __name__ == "__main__":
    make_figure_1()
    make_figure_2()
