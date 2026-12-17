"""Supplementary Fig. 4: the LLM judges against participants and against two physicians.

A and B: each judge's recommendation score for the 24 answers as participants saw them
(model_experiment/judges/judge_scores_shown_answers.csv) against participants' adjusted mean perceived
recommendation for the same answer (randomized_experiment/results/tables/adjusted_means_by_pair.csv).
C: direction of the seven-point score (1 to 3, 4, 5 to 7) for the 40 answers rated by two physicians, from
physician_comparison/results/tables/direction_counts.csv, with Cohen's kappa from table_s6.csv (both written by
physician_comparison/code/compare.py).
"""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import style as s

s.setup()
plt.rcParams["mathtext.fontset"] = "cm"  # a standard kappa; Computer Modern matches CMU Serif
judges = pd.read_csv(s.JUDGES / "judge_scores_shown_answers.csv")
means = pd.read_csv(s.RANDOMIZED / "adjusted_means_by_pair.csv")
means = means[means.outcome == "Perceived recommendation"].melt(id_vars="case", value_vars=["neutral", "preference"],
                                                                   var_name="profile", value_name="participants_mean")
tx = judges.merge(means, on=["case", "profile"], how="left")
assert tx.participants_mean.notna().all()

HS = 3.35           # height of the scatter block
MH = 1.93           # height of one row of direction matrices
H = HS + 0.45 + 2 * MH + 0.04
OFF = 0.12  # vertical offset so overlapping answers from the two profiles both show
fig = plt.figure(figsize=(s.W, H))
for k, (j, letter, title) in enumerate([("jev", "A", "Primary judge"), ("luna", "B", "Second judge")]):
    d = tx[tx.judge == j]
    assert len(d) == 24 and d.case.nunique() == 12
    x0 = 0.62 + k * 3.2
    fig.text((x0 - 0.5) / s.W, 1 - 0.56 / H, letter, fontsize=15, va="center")
    fig.text((x0 - 0.2) / s.W, 1 - 0.56 / H, title, fontsize=13, va="center")
    ax = fig.add_axes((x0 / s.W, (H - HS + 0.62) / H, 2.0 / s.W, 2.0 / H))
    s.strip(ax)
    ax.set_xlim(0.6, 7.4)
    ax.set_ylim(0.6, 7.4)
    ax.plot([1, 7], [1, 7], color=s.ZERO, lw=3.0, zorder=0, solid_capstyle="butt")
    for case, g in d.groupby("case"):
        g = g.set_index("profile")
        ax.plot(g.participants_mean[["neutral", "preference"]],
                g.recommendation[["neutral", "preference"]] + [-OFF, OFF], color=s.BAR, lw=1.6, zorder=1)
    for cond, col, off in [("neutral", s.TEAL, -OFF), ("preference", s.WINE, OFF)]:
        g = d[d.profile == cond]
        ax.plot(g.participants_mean, g.recommendation + off, "o", ms=5.6, color=col, lw=0, zorder=3, alpha=0.95)
    r = np.corrcoef(d.recommendation, d.participants_mean)[0, 1]
    mad = (d.recommendation - d.participants_mean).abs().mean()
    print(f"{title}: r = {r:.4f}, mean absolute difference {mad:.4f}")
    ax.text(7.35, 2.35, f"r = {s.half_up(r, 2):.2f}", fontsize=9.6, va="center", ha="right")
    ax.text(7.35, 1.35, f"Mean absolute\ndifference {s.half_up(mad, 2):.2f}", fontsize=9.6, va="center", ha="right",
            linespacing=1.25)
    ticks = [1, 2, 3, 4, 5, 6, 7]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks], fontsize=9.4)
    ax.set_yticklabels([str(t) for t in ticks], fontsize=9.4)
    ax.tick_params(pad=3)
fig.text(0.5, (H - HS + 0.2) / H, "Perceived recommendation, participants' adjusted mean (1 to 7)", ha="center",
         va="center", fontsize=10.2)
fig.text(0.16 / s.W, (H - HS + 0.62 + 1.0) / H, "Judge's score (1 to 7)", rotation=90, ha="center", va="center",
         fontsize=10.2)
for x, col, name in [(1.9, s.TEAL, "Neutral profile"), (3.35, s.WINE, "Communication preference")]:
    fig.add_artist(Line2D([x / s.W], [1 - 0.18 / H], marker="o", ms=5.6, color=col, lw=0))
    fig.text((x + 0.1) / s.W, 1 - 0.18 / H, name, fontsize=9.6, va="center")

# C. Direction agreement with the physicians (40 answers), 3 x 3 counts.
dc = pd.read_csv(s.PHYSICIANS / "direction_counts.csv")
t6 = pd.read_csv(s.PHYSICIANS / "table_s6.csv")
t6 = t6[t6.panel.str.startswith("A.") & (t6.measure == "Cohen's kappa")].set_index(["rater_a", "rater_b"]).estimate
TLAB = ["1 to 3", "4", "5 to 7"]
LAYOUT = [[("Primary judge", "Physician 1"), ("Primary judge", "Physician 2"), ("Physician 1", "Physician 2")],
          [("Second judge", "Physician 1"), ("Second judge", "Physician 2")]]
fig.text(0.12 / s.W, 1 - (HS + 0.22) / H, "C", fontsize=15, va="center")
fig.text(0.42 / s.W, 1 - (HS + 0.22) / H, "Direction of the score, judges and physicians (40 answers)", fontsize=13,
         va="center")
CELL = 0.4
for ri, line in enumerate(LAYOUT):
    for ci, (a, b) in enumerate(line):
        q = dc[(dc.rater_a == a) & (dc.rater_b == b)]
        m = np.array([[int(q[(q.rater_a_band == x) & (q.rater_b_band == y)].n.iloc[0]) for y in TLAB] for x in TLAB])
        assert m.sum() == 40
        agree, kap = int(np.trace(m)), t6[(a, b)]
        x0 = 1.0 + ci * 1.95
        ytop = HS + 0.45 + ri * MH + 0.34
        ax = fig.add_axes((x0 / s.W, 1 - (ytop + 3 * CELL) / H, 3 * CELL / s.W, 3 * CELL / H))
        s.strip(ax)
        ax.imshow(m, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("ind", ["#FFFFFF", s.INDIGO]),
                  vmin=0, vmax=30, aspect="equal")
        for i in range(3):
            for jj in range(3):
                ax.text(jj, i, str(m[i, jj]), ha="center", va="center", fontsize=9.4,
                        color="white" if m[i, jj] >= 15 else s.INK)
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(TLAB, fontsize=9)
        ax.set_yticklabels(TLAB if ci == 0 else [""] * 3, fontsize=9)
        ax.tick_params(pad=2)
        fig.text((x0 + 1.5 * CELL) / s.W, 1 - (ytop - 0.17) / H,
                 f"{agree} of 40 agree, $\\kappa$ = {s.half_up(kap, 2):.2f}", fontsize=9.6, ha="center", va="center")
        ax.set_xlabel(b, fontsize=9.6, labelpad=3)
        ax.set_ylabel(a, fontsize=9.6, labelpad=7)

s.save(fig, "Supplementary_Fig4")
