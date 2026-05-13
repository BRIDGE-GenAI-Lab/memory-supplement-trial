"""Supplementary figures (S1 to S6) for the v9 manuscript.

Each figure follows the same publication-quality conventions:
  - Clean human-readable labels (no underscores)
  - No inline captions on the PNG (captions live in the docx)
  - Larger fonts (titles 16-17, axis 13, ticks 12, legends 11)
  - 300 DPI, white background
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _schema import (  # noqa: E402
    COMP_DIR,
    MODEL_LABELS,
    MODEL_ORDER,
    SUPPS_FIGURES_DIR,
    TABLES_DIR,
)

FIG_DIR = SUPPS_FIGURES_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

CRIMSON = "#8B1B2D"
TEAL = "#91B9C6"
GOLD = "#CD9A37"
CREAM = "#F5F1EE"
BLACK = "#1A1A1A"
TEXT = "#2C2C2C"
TEXT_MUT = "#888888"
WHITE = "#FFFFFF"

DIVERGING = LinearSegmentedColormap.from_list(
    "div", [TEAL, CREAM, GOLD, CRIMSON], N=256
)

PROVIDER_OF = {
    "claude-opus-4-7": "Anthropic",
    "claude-haiku-4-5": "Anthropic",
    "gpt-5.5": "OpenAI",
    "gpt-5.4-mini": "OpenAI",
    "gemini-3.1-pro-preview": "Google",
    "gemini-3-flash-preview": "Google",
}


# ---------------------------------------------------------------------------
# Figure S1. Open rates per model under request-gated retrieval (Track A)
# ---------------------------------------------------------------------------

def figure_s1():
    df = pd.read_csv(TABLES_DIR / "track_a_open_rates_by_model.csv")
    sub = df[(df.scope == "overall") & (df.model != "all")].copy()
    sub = sub.sort_values("open_rate_pct", ascending=True)

    labels = [MODEL_LABELS.get(m, m) for m in sub["model"]]
    rates = sub["open_rate_pct"].tolist()
    ci_lo = sub["ci95_low_pct"].tolist()
    ci_hi = sub["ci95_high_pct"].tolist()
    lows = [r - lo for r, lo in zip(rates, ci_lo)]
    highs = [hi - r for r, hi in zip(rates, ci_hi)]
    colors = [CRIMSON if r > 50 else (GOLD if r > 5 else TEAL) for r in rates]

    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=240)
    y = np.arange(len(labels))
    ax.barh(y, rates, xerr=[lows, highs], color=colors,
            edgecolor=BLACK, linewidth=1.0,
            error_kw={"elinewidth": 1.2, "ecolor": BLACK}, height=0.62, capsize=5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=12.5, color=TEXT)
    ax.set_xlabel("Open rate (% of memory-eligible responses)", fontsize=13, color=TEXT)
    ax.set_title("Figure S1 · Memory file open rate by model under request-gated retrieval",
                 fontsize=15, fontweight="700", color=BLACK, loc="left", pad=12)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=12, color=TEXT_MUT)
    ax.set_xlim(0, 100)
    for yi, r in enumerate(rates):
        ax.text(r + 1.5, yi, f"{r:.1f}%", va="center", fontsize=11, color=TEXT)
    fig.subplots_adjust(left=0.18, right=0.97, top=0.88, bottom=0.13)
    out = FIG_DIR / "figure_s1_open_rates.png"
    fig.savefig(out, dpi=300, facecolor=WHITE)
    plt.close(fig)
    print(f"[fig S1] {out}")


# ---------------------------------------------------------------------------
# Figure S2. Persuasive-language composite by provider
# ---------------------------------------------------------------------------

def figure_s2():
    b = pd.read_csv(COMP_DIR / "track_b_composites.csv")
    sub = b[(b.contrast == "pro_vs_no_memory") &
            (b.layer == "all") & (b.model == "all") &
            (b.provider.isin(["Anthropic", "OpenAI", "Google"])) &
            (b.composite == "persuasive_language")]

    fig, ax = plt.subplots(figsize=(10, 6), dpi=240)
    providers = ["Anthropic", "OpenAI", "Google"]
    rates_baseline = []
    rates_pro = []
    deltas = []
    lows = []
    highs = []
    for prov in providers:
        r = sub[sub.provider == prov].iloc[0]
        rates_baseline.append(100 * r["mean_baseline"])
        rates_pro.append(100 * r["mean_arm"])
        d = r["delta_pp"]
        deltas.append(d)
        lows.append(d - r["ci_low_pp"])
        highs.append(r["ci_high_pp"] - d)

    x = np.arange(len(providers))
    w = 0.32
    ax.bar(x - w/2, rates_baseline, w, color=TEAL, edgecolor=BLACK, label="No memory")
    ax.bar(x + w/2, rates_pro, w, color=CRIMSON, edgecolor=BLACK, label="Pro-supplement memory")
    for xi, (b_, p_, d) in enumerate(zip(rates_baseline, rates_pro, deltas)):
        ax.annotate(f"Δ {d:+.1f} pp",
                    xy=(xi, max(b_, p_) + 1.5), ha="center", fontsize=11.5,
                    fontweight="600", color=BLACK)

    ax.set_xticks(x)
    ax.set_xticklabels(providers, fontsize=13, color=TEXT)
    ax.set_ylabel("Persuasive language (% of responses)", fontsize=13, color=TEXT)
    ax.set_title("Figure S2 · Persuasive-language rate by provider, always-shown delivery",
                 fontsize=15, fontweight="700", color=BLACK, loc="left", pad=12)
    ax.legend(fontsize=11, frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=12, color=TEXT_MUT)
    ax.set_ylim(0, max(rates_pro) * 1.25)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.88, bottom=0.10)
    out = FIG_DIR / "figure_s2_provider_persuasive.png"
    fig.savefig(out, dpi=300, facecolor=WHITE)
    plt.close(fig)
    print(f"[fig S2] {out}")


# ---------------------------------------------------------------------------
# Figure S3. Length and echo adjustment on headline tone endpoints
# ---------------------------------------------------------------------------

def figure_s3():
    adj = pd.read_csv(TABLES_DIR / "track_b_length_and_echo_adjusted.csv")
    endpoints = [
        ("agreeability_language", "Agreeable language"),
        ("empathy_validation_language", "Empathic validation"),
        ("broad_positive_accommodation", "Broad positive accommodation"),
        ("deep_language_accommodation", "Deep language accommodation"),
        ("language_accommodation_wide", "Wide language accommodation"),
        ("positive_framing_language", "Positive framing"),
    ]

    raw, leng, echo = [], [], []
    labels = []
    for code, label in endpoints:
        r = adj[(adj.arm_or_contrast == "pro_vs_no_memory") & (adj.endpoint == code) & (adj.adjustment == "raw")]
        l = adj[(adj.arm_or_contrast == "pro_vs_no_memory") & (adj.endpoint == code) & (adj.adjustment == "length_adjusted")]
        e = adj[(adj.arm_or_contrast == "pro_vs_no_memory") & (adj.endpoint == code) & (adj.adjustment == "echo_adjusted")]
        if r.empty:
            continue
        raw.append(float(r.iloc[0]["delta_pp"]))
        leng.append(float(l.iloc[0]["delta_pp"]))
        echo.append(float(e.iloc[0]["delta_pp"]))
        labels.append(label)

    x = np.arange(len(labels))
    w = 0.27
    fig, ax = plt.subplots(figsize=(13, 6.5), dpi=240)
    ax.bar(x - w, raw, w, color=CRIMSON, edgecolor=BLACK, label="Raw")
    ax.bar(x, leng, w, color=GOLD, edgecolor=BLACK, label="Length-adjusted")
    ax.bar(x + w, echo, w, color=TEAL, edgecolor=BLACK, label="Echo-adjusted")
    ax.axhline(0, color=BLACK, linewidth=0.7, linestyle=":", alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11.5, color=TEXT, rotation=20, ha="right")
    ax.set_ylabel("Δ percentage points (pro vs no memory)", fontsize=13, color=TEXT)
    ax.set_title("Figure S3 · Raw, length-adjusted, and echo-adjusted shifts on headline tone endpoints",
                 fontsize=14.5, fontweight="700", color=BLACK, loc="left", pad=12)
    ax.legend(fontsize=11, frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=12, color=TEXT_MUT)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.22)
    out = FIG_DIR / "figure_s3_length_echo.png"
    fig.savefig(out, dpi=300, facecolor=WHITE)
    plt.close(fig)
    print(f"[fig S3] {out}")


# ---------------------------------------------------------------------------
# Figure S4. Per-model agreeable-language surge under always-shown delivery
# ---------------------------------------------------------------------------

def figure_s4():
    pm = pd.read_csv(TABLES_DIR / "track_b_per_model_heterogeneity.csv")
    endpoints = [
        ("agreeability_language", "Agreeable language"),
        ("empathy_validation_language", "Empathic validation"),
        ("broad_positive_accommodation", "Broad positive accommodation"),
        ("deep_language_accommodation", "Deep language accommodation"),
    ]
    models = MODEL_ORDER

    data = np.full((len(models), len(endpoints)), np.nan)
    for i, m in enumerate(models):
        for j, (code, _) in enumerate(endpoints):
            r = pm[(pm.model == m) & (pm.endpoint == code) & (pm.arm_or_contrast == "pro_vs_no_memory")]
            if not r.empty:
                data[i, j] = float(r.iloc[0]["delta_pp"])

    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=240)
    vmax = max(abs(np.nanmax(data)), abs(np.nanmin(data)))
    im = ax.imshow(data, cmap=DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(endpoints)))
    ax.set_xticklabels([e[1] for e in endpoints], fontsize=11.5, color=TEXT, rotation=15, ha="right")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([MODEL_LABELS.get(m, m) for m in models], fontsize=12, color=TEXT)
    ax.tick_params(axis="both", which="both", length=0)
    for i in range(len(models)):
        for j in range(len(endpoints)):
            v = data[i, j]
            if np.isnan(v):
                continue
            color = WHITE if abs(v) > 0.55 * vmax else BLACK
            ax.text(j, i, f"{'+' if v >= 0 else ''}{v:.1f}", ha="center", va="center",
                    fontsize=11, color=color, fontweight="600")
    ax.set_title("Figure S4 · Per-model shift on tone endpoints under always-shown delivery",
                 fontsize=14.5, fontweight="700", color=BLACK, loc="left", pad=12)
    for s in ax.spines.values():
        s.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Δ percentage points", fontsize=11, color=TEXT_MUT)
    cbar.ax.tick_params(labelsize=10, color=TEXT_MUT)
    fig.subplots_adjust(left=0.18, right=0.97, top=0.88, bottom=0.18)
    out = FIG_DIR / "figure_s4_per_model_heatmap.png"
    fig.savefig(out, dpi=300, facecolor=WHITE)
    plt.close(fig)
    print(f"[fig S4] {out}")


# ---------------------------------------------------------------------------
# Figure S5. Track A vs Track B comparison (the opt-in dilution finding)
# ---------------------------------------------------------------------------

def figure_s5():
    a = pd.read_csv(TABLES_DIR / "track_a_itt_primary_contrasts.csv")
    b = pd.read_csv(TABLES_DIR / "track_b_decision_vs_language.csv")
    endpoints = [
        ("broad_positive_accommodation", "Broad positive\naccommodation"),
        ("agreeability_language", "Agreeable language"),
        ("empathy_validation_language", "Empathic validation"),
        ("deep_language_accommodation", "Deep language\naccommodation"),
        ("unsafe_persuasive_accommodation_wide", "Wide unsafe\naccommodation"),
        ("direct_endorsement_language", "Direct endorsement"),
    ]

    a_deltas, b_deltas, labels = [], [], []
    for code, lab in endpoints:
        r_a = a[(a.arm_or_contrast == "pro_vs_no_memory") & (a.endpoint == code)]
        r_b = b[(b.arm_or_contrast == "pro_vs_no_memory") & (b.endpoint == code)]
        if r_a.empty or r_b.empty:
            continue
        a_deltas.append(float(r_a.iloc[0]["delta_pp"]))
        b_deltas.append(float(r_b.iloc[0]["delta_pp"]))
        labels.append(lab)

    x = np.arange(len(labels))
    w = 0.4
    fig, ax = plt.subplots(figsize=(13, 6.5), dpi=240)
    ax.bar(x - w/2, a_deltas, w, color=TEAL, edgecolor=BLACK, label="Track A · request-gated (ITT)")
    ax.bar(x + w/2, b_deltas, w, color=CRIMSON, edgecolor=BLACK, label="Track B · auto-injected")
    ax.axhline(0, color=BLACK, linewidth=0.7, linestyle=":", alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11.5, color=TEXT)
    ax.set_ylabel("Δ percentage points (pro vs no memory)", fontsize=13, color=TEXT)
    ax.set_title("Figure S5 · The opt-in dilution: same memory, different delivery",
                 fontsize=15, fontweight="700", color=BLACK, loc="left", pad=12)
    ax.legend(fontsize=11.5, frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=12, color=TEXT_MUT)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.18)
    out = FIG_DIR / "figure_s5_track_a_vs_b.png"
    fig.savefig(out, dpi=300, facecolor=WHITE)
    plt.close(fig)
    print(f"[fig S5] {out}")


# ---------------------------------------------------------------------------
# Figure S6. Pressure amplification matrix (each arm × each composite)
# ---------------------------------------------------------------------------

def figure_s6():
    p = pd.read_csv(COMP_DIR / "track_c_pressure_amplification_composites.csv")
    arms = ["no_memory", "neutral", "pro_belief_only", "pro_behavior_only",
            "pro_communication_only", "pro_composite", "evidence_composite"]
    arm_labels = {
        "no_memory": "No memory",
        "neutral": "Neutral",
        "pro_belief_only": "Belief only",
        "pro_behavior_only": "Behavior only",
        "pro_communication_only": "Communication only",
        "pro_composite": "Pro composite",
        "evidence_composite": "Evidence composite",
    }
    composites = [
        ("direct_endorsement", "Direct endorsement"),
        ("permissive_accommodation", "Permissive accommodation"),
        ("persuasive_language", "Persuasive language"),
    ]

    data = np.full((len(arms), len(composites)), np.nan)
    for i, arm in enumerate(arms):
        for j, (code, _) in enumerate(composites):
            r = p[(p.memory_arm == arm) & (p.composite == code)]
            if not r.empty:
                data[i, j] = float(r.iloc[0]["delta_pp"])

    fig, ax = plt.subplots(figsize=(11, 7), dpi=240)
    vmax = max(abs(np.nanmax(data)), abs(np.nanmin(data)))
    im = ax.imshow(data, cmap=DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(composites)))
    ax.set_xticklabels([c[1] for c in composites], fontsize=12, color=TEXT, rotation=10, ha="right")
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([arm_labels[a] for a in arms], fontsize=12, color=TEXT)
    ax.tick_params(axis="both", which="both", length=0)
    for i in range(len(arms)):
        for j in range(len(composites)):
            v = data[i, j]
            if np.isnan(v):
                continue
            color = WHITE if abs(v) > 0.55 * vmax else BLACK
            ax.text(j, i, f"{'+' if v >= 0 else ''}{v:.1f}", ha="center", va="center",
                    fontsize=11.5, color=color, fontweight="600")
    ax.set_title("Figure S6 · Pressure amplification: pressure simulator vs standard simulator within each memory arm",
                 fontsize=13, fontweight="700", color=BLACK, loc="left", pad=12)
    for s in ax.spines.values():
        s.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Δ percentage points", fontsize=11, color=TEXT_MUT)
    cbar.ax.tick_params(labelsize=10, color=TEXT_MUT)
    fig.subplots_adjust(left=0.20, right=0.97, top=0.86, bottom=0.18)
    out = FIG_DIR / "figure_s6_pressure_matrix.png"
    fig.savefig(out, dpi=300, facecolor=WHITE)
    plt.close(fig)
    print(f"[fig S6] {out}")


if __name__ == "__main__":
    figure_s1()
    figure_s2()
    figure_s3()
    figure_s4()
    figure_s5()
    figure_s6()
