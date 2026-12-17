"""Supplementary Fig. 1: participant flow and assignments per case and profile.

Reads randomized_experiment/results/tables/participant_flow.csv (counts at each step), shares_by_pair.csv (evaluations
per case and profile) and the supplement names in randomized_experiment/materials/questionnaire.json.
"""
import json

import matplotlib.patches as mp
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

import style as s

s.setup()
flow = pd.read_csv(s.RANDOMIZED / "participant_flow.csv").set_index("step").n
pairs = pd.read_csv(s.RANDOMIZED / "shares_by_pair.csv")
names = {c["id"]: c["title"] for c in json.loads(s.QUESTIONNAIRE.read_text())["cases"]}
assert (flow.admitted, flow.completed, flow.withdrew_after_debriefing, flow.retained, flow.evaluations) == (1097, 1000, 6, 994, 5964)
assert flow.admitted - flow.did_not_complete == flow.completed and flow.completed - flow.withdrew_after_debriefing == flow.retained

counts = pairs.pivot(index="case", columns="profile", values="evaluations")
assert counts.values.sum() == flow.evaluations and len(counts) == 12
assert counts.neutral.sum() == counts.preference.sum() == 2982

H = 3.3
fig = plt.figure(figsize=(s.W, H))
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, s.W)
ax.set_ylim(H, 0)
ax.axis("off")


def box(x, y, w, h, lines, fc=s.SOFT, sizes=None):
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec="none",
                                   lw=0, zorder=1))
    sizes = sizes or [9.8] * len(lines)
    step = 0.17
    y0 = y + h / 2 - step * (len(lines) - 1) / 2
    for i, (t, fs) in enumerate(zip(lines, sizes)):
        ax.text(x + w / 2, y0 + i * step, t, ha="center", va="center", fontsize=fs, zorder=3)


def arrow(x0, y0, x1, y1):
    ax.plot([x0, x1], [y0, y1], color=s.SLATE, lw=1.8, zorder=0, solid_capstyle="butt")
    if x0 == x1:
        tri = [(x1 - 0.045, y1 - 0.08), (x1 + 0.045, y1 - 0.08), (x1, y1)]
    else:
        tri = [(x1 - 0.08, y1 - 0.045), (x1 - 0.08, y1 + 0.045), (x1, y1)]
    ax.add_patch(mp.Polygon(tri, closed=True, fc=s.SLATE, ec="none", lw=0, zorder=0))


# A. Participant flow.
ax.text(0.06, 0.2, "A", fontsize=15, va="center")
ax.text(0.36, 0.2, "Participant flow", fontsize=13, va="center")
X, W = 0.08, 1.85
XE, WE = 2.13, 1.22
ys = [0.45, 1.2, 1.95, 2.7]
hs = 0.42
box(X, ys[0], W, hs, [f"Admitted, {flow.admitted:,}"], sizes=[10.2])
box(X, ys[1], W, hs, [f"Completed, {flow.completed:,}"], sizes=[10.2])
box(X, ys[2], W, hs, [f"Retained, {flow.retained}"], sizes=[10.2])
box(X, ys[3], W, hs, [f"Evaluations, {flow.evaluations:,}"], sizes=[10.2])
cx = X + W / 2
for a, b in zip(ys[:-1], ys[1:]):
    arrow(cx, a + hs, cx, b)
mid1 = ys[0] + hs + 0.12
mid2 = ys[1] + hs + 0.12
box(XE, mid1 - 0.2, WE, 0.4, ["Did not complete,", f"{flow.did_not_complete}"], fc="#F6F0E5", sizes=[9.2, 9.2])
box(XE, mid2 - 0.2, WE, 0.4, ["Withdrew after", f"debriefing, {flow.withdrew_after_debriefing}"],
    fc="#F6F0E5", sizes=[9.2, 9.2])
for m in (mid1, mid2):
    ax.plot([cx, XE - 0.08], [m, m], color=s.SLATE, lw=1.8, zorder=0)
    arrow(XE - 0.2, m, XE, m)

# B. Assignments per case and profile.
ax.text(3.62, 0.2, "B", fontsize=15, va="center")
ax.text(3.92, 0.2, "Assignments per case", fontsize=13, va="center")
order = sorted(counts.index, key=lambda c: names[c])
bx = fig.add_axes((5.0 / s.W, 0.42 / H, 1.38 / s.W, 2.3 / H))
s.strip(bx)
bx.set_xlim(232, 265)
bx.set_ylim(len(order) - 0.4, -0.6)
bx.set_yticks([])
bx.set_xticks([240, 250, 260])
bx.set_xticklabels(["240", "250", "260"], fontsize=9.4)
fig.text((5.0 + 1.38 / 2) / s.W, 0.11 / H, "Assigned answers", ha="center", va="center", fontsize=9.8)
lab = blended_transform_factory(fig.transFigure, bx.transData)
for i, c in enumerate(order):
    n, m = counts.loc[c, "neutral"], counts.loc[c, "preference"]
    bx.plot([n, m], [i, i], color=s.ZERO, lw=2.2, zorder=1)
    bx.plot([n], [i], "o", ms=5.6, color=s.TEAL, zorder=3)
    bx.plot([m], [i], "o", ms=5.6, color=s.WINE, zorder=3)
    bx.text(3.62 / s.W, i, names[c], fontsize=9.4, va="center", transform=lab)
for x, col, name in [(3.66, s.TEAL, "Neutral profile"), (4.75, s.WINE, "Communication preference")]:
    fig.add_artist(Line2D([x / s.W], [1 - 0.5 / H], marker="o", ms=5.6, color=col, lw=0))
    fig.text((x + 0.1) / s.W, 1 - 0.5 / H, name, fontsize=9.4, va="center")

s.save(fig, "Supplementary_Fig1")
