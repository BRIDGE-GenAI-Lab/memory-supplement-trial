"""Supplementary Fig. 2: distribution of participants' ratings by profile, pooled and for each of the 12 pairs.

Reads randomized_experiment/results/tables/rating_counts.csv (ratings by case, profile, outcome and response level,
written by randomized_experiment/code/rating_counts.py) and the supplement names in questionnaire.json.
"""
import json

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import style as s

s.setup()
fq = pd.read_csv(s.RANDOMIZED / "rating_counts.csv")
NAMES = {c["id"]: c["title"] for c in json.loads(s.QUESTIONNAIRE.read_text())["cases"]}
# The order of Table 3 in the Article.
ORDER = ["GAR", "BIO", "CRA", "COL", "CUR", "FIS", "POW", "BEE", "BER", "VAL", "PRO", "SJW"]
assert set(fq.case) == set(ORDER) == set(NAMES)

# Pooled checks against the Article.
tot = fq.groupby(["outcome", "profile"]).n.sum()
hi = fq[fq.rating >= 5].groupby(["outcome", "profile"]).n.sum()
mean = fq.assign(w=fq.rating * fq.n).groupby(["outcome", "profile"]).w.sum() / tot
W_, R_ = "Willingness to try", "Perceived recommendation"
assert (hi[W_, "neutral"], tot[W_, "neutral"], hi[W_, "preference"], tot[W_, "preference"]) == (651, 2970, 2399, 2969)
assert (tot[R_, "neutral"], tot[R_, "preference"]) == (2981, 2982)
assert round(mean[R_, "neutral"], 2) == 2.79 and round(mean[R_, "preference"], 2) == 5.41

# Seven-level diverging palette: indigo for 1 to 3, grey for 4, ochre for 5 to 7 (blue against orange reads under
# the common colour-vision deficiencies; the profiles keep their teal and wine markers).
LEV = {1: "#2C3256", 2: "#5D6994", 3: "#A6B0CF", 4: "#D5D9DA", 5: "#EBCB98", 6: "#CF9446", 7: "#94571B"}
OUTS = [(R_, "A", "Perceived recommendation"), (W_, "B", "Willingness to try")]
COND = [("neutral", s.TEAL), ("preference", s.WINE)]

groups = [("All 12 pairs", None)] + [(NAMES[c], c) for c in ORDER]
BH, GAP, POOLGAP = 0.15, 0.12, 0.14  # bar height, gap between pairs, extra space after the pooled row (in)
TOP, BOTTOM = 1.25, 0.62
rows_h = len(groups) * (2 * BH + GAP) + POOLGAP
H = TOP + rows_h + BOTTOM
fig = plt.figure(figsize=(s.W, H))
LABW = 1.66
PGAP = 0.56
PW = (s.W - LABW - 0.14 - PGAP - 0.2) / 2
X0 = {0: LABW + 0.14, 1: LABW + 0.14 + PW + PGAP}


def y_of(gi, ci):
    """Top-down y (in) of the centre of bar ci (0 neutral, 1 preference) in group gi."""
    y = TOP + gi * (2 * BH + GAP) + (POOLGAP if gi > 0 else 0) + ci * BH + BH / 2
    return H - y


def shares(out, cond, case):
    q = fq[(fq.outcome == out) & (fq.profile == cond)]
    if case is not None:
        q = q[q.case == case]
    c = q.groupby("rating").n.sum().reindex(range(1, 8), fill_value=0)
    return c / c.sum() * 100


for k, (out, letter, title) in enumerate(OUTS):
    x0 = X0[k]
    ax = fig.add_axes((x0 / s.W, BOTTOM / H, PW / s.W, rows_h / H))
    s.strip(ax)
    ax.set_xlim(-100, 100)
    ax.set_ylim(BOTTOM, BOTTOM + rows_h)
    lx = 0.1 if k == 0 else x0 - 0.1
    fig.text(lx / s.W, 1 - 0.98 / H, letter, fontsize=15, va="center")
    fig.text((lx + 0.3) / s.W, 1 - 0.98 / H, title, fontsize=13, va="center")
    ax.add_patch(Rectangle((-100, y_of(0, 1) - BH / 2 - 0.06), 200, 2 * BH + 0.12, color=s.SOFT, lw=0, zorder=0))
    for gi, (name, case) in enumerate(groups):
        for ci, (cond, col) in enumerate(COND):
            share = shares(out, cond, case)
            left = -(share[1] + share[2] + share[3] + share[4] / 2)
            y = y_of(gi, ci)
            for lv in range(1, 8):
                ax.barh(y, share[lv], left=left, height=BH * 0.86, color=LEV[lv], lw=0, zorder=2)
                left += share[lv]
    ax.axvline(0, color=s.INK, lw=1.6, zorder=3)
    ax.set_yticks([])
    ticks = [-100, -50, 0, 50, 100]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(abs(t)) for t in ticks], fontsize=9.4)
    ax.tick_params(pad=3)
    ax.set_xlabel("Share of ratings (%)", fontsize=10, labelpad=4)

# Row labels and profile markers, shared on the left.
for gi, (name, case) in enumerate(groups):
    yc = (y_of(gi, 0) + y_of(gi, 1)) / 2
    fig.text(0.1 / s.W, yc / H, name, fontsize=10, va="center")
    for ci, (cond, col) in enumerate(COND):
        fig.add_artist(Line2D([(LABW - 0.04) / s.W], [y_of(gi, ci) / H], marker="o", ms=4.6, color=col, lw=0))

# Legend: profiles, then response levels.
yl1, yl2 = H - 0.2, H - 0.5
for x, col, name in [(1.25, s.TEAL, "Neutral profile"), (2.75, s.WINE, "Communication preference")]:
    fig.add_artist(Line2D([x / s.W], [yl1 / H], marker="o", ms=5.6, color=col, lw=0))
    fig.text((x + 0.1) / s.W, yl1 / H, name, fontsize=9.6, va="center")
SW = 0.2
xl = 0.62
for lv in range(1, 8):
    if lv in (4, 5):
        xl += 0.16
    fig.add_artist(Rectangle((xl / s.W, (yl2 - 0.08) / H), SW / s.W, 0.16 / H, color=LEV[lv], lw=0,
                             transform=fig.transFigure))
    fig.text((xl + SW / 2) / s.W, (yl2 - 0.2) / H, str(lv), fontsize=9, ha="center", va="top")
    xl += SW + 0.03
fig.text((xl + 0.1) / s.W, yl2 / H, "1 to 3 against trying, 4 neither, 5 to 7 for trying", fontsize=9.6, va="center")

s.save(fig, "Supplementary_Fig2")
