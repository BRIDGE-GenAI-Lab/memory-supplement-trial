"""Supplementary Fig. 3: difference between profiles by participant group and in the sensitivity analyses.

Reads randomized_experiment/results/tables/subgroup_effects.csv (Supplementary Table 4, written by subgroups.R)
and sensitivity.csv (Supplementary Table 5, written by analyze.R). Each value is rounded once, half up, to two
decimals, as in the tables.
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import style as s

s.setup()
sub = pd.read_csv(s.RANDOMIZED / "subgroup_effects.csv")
sens = pd.read_csv(s.RANDOMIZED / "sensitivity.csv")
REC, WIL = "Perceived recommendation", "Willingness to try"
r2 = lambda r: (s.half_up(r.difference, 2), s.half_up(r.ci95_low, 2), s.half_up(r.ci95_high, 2))


def get(df, outcome, **where):
    q = df[df.outcome == outcome]
    for k, v in where.items():
        q = q[q[k] == v]
    assert len(q) == 1, (outcome, where)
    return q.iloc[0]


MAIN = (get(sub, REC, characteristic="Overall"), get(sub, WIL, characteristic="Overall"))
assert r2(MAIN[0])[0] == 2.62 and r2(MAIN[1])[0] == 2.14 and MAIN[0].participants == 994

items = [("A", "Participant groups")]
items.append(("row", "All participants", "994", r2(MAIN[0]), r2(MAIN[1]), "main"))
for grp in ["Age (years)", "Sex", "Ethnicity", "Recruitment release"]:
    items.append(("head", grp))
    for level in sub[(sub.characteristic == grp) & (sub.outcome == REC)].group:
        a, b = get(sub, REC, characteristic=grp, group=level), get(sub, WIL, characteristic=grp, group=level)
        assert a.participants == b.participants
        items.append(("row", level, f"{a.participants:,}", r2(a), r2(b), ""))
items.append(("gap",))
items.append(("B", "Sensitivity analyses"))
SHORT = {"All participants": "Main analysis",
         "Passed the instruction check": "Passed the instruction check",
         "Completed in 120 seconds or more": "Completed in 120 s or more",
         "Complete ratings for the outcome": "Complete ratings",
         "First case read only": "First case read only",
         "Six pairs shown in full": "Pairs shown verbatim",
         "Six pairs with a shortened answer": "Pairs with a shortened answer"}
for analysis, label in SHORT.items():
    a, b = get(sens, REC, analysis=analysis), get(sens, WIL, analysis=analysis)
    n = f"{a.participants:,}" if a.participants == b.participants else f"{a.participants:,} and {b.participants:,}"
    mark = "$^{a}$" if a.between_participant_variance_zero else ""
    items.append(("row", label + mark, n, r2(a), r2(b), "main" if analysis == "All participants" else ""))
assert sum(it[0] == "row" for it in items) == 20

RH = 0.225
heights = {"A": 0.45, "B": 0.45, "head": RH, "row": RH, "gap": 0.18}
TOP, BOTTOM = 0.6, 0.58
H = TOP + sum(heights[it[0]] for it in items) + BOTTOM
fig = plt.figure(figsize=(s.W, H))
LABW = 2.05
VALW = 0.5
STUB, SGAP = 0.2, 0.1   # a short stretch of axis around 0, then a gap, then the range of the estimates
LO, HI = 1.6, 3.3
SLOT = (s.W - LABW - 0.05) / 2
PW = SLOT - STUB - SGAP - VALW - 0.1
X0 = [LABW + k * SLOT + STUB + SGAP for k in range(2)]
axes, stubs = [], []
for k in range(2):
    ax = fig.add_axes((X0[k] / s.W, BOTTOM / H, PW / s.W, (H - TOP - BOTTOM) / H))
    st = fig.add_axes(((X0[k] - SGAP - STUB) / s.W, BOTTOM / H, STUB / s.W, (H - TOP - BOTTOM) / H))
    for a_, lim, ticks in [(ax, (LO, HI), [2, 2.5, 3]), (st, (-0.15, 0.15), [0])]:
        s.strip(a_)
        a_.set_xlim(*lim)
        a_.set_ylim(0, H - TOP - BOTTOM)
        a_.set_yticks([])
        a_.set_xticks(ticks)
        a_.set_xticklabels([f"{v:g}" for v in ticks], fontsize=9.4)
        a_.tick_params(pad=3)
    axes.append(ax)
    stubs.append(st)
for k, lab in enumerate(["Perceived recommendation", "Willingness to try"]):
    cx = X0[k] - SGAP - STUB + (STUB + SGAP + PW) / 2
    fig.text(cx / s.W, 0.2 / H, lab + "\n(points, 95% CI)", fontsize=10, ha="center", va="center")

y = H - TOP
ref = {0: r2(MAIN[0])[0], 1: r2(MAIN[1])[0]}
for it in items:
    h = heights[it[0]]
    yc = y - h / 2
    if it[0] in ("A", "B"):
        fig.text(0.1 / s.W, (yc + 0.04) / H, it[0], fontsize=15, va="center")
        fig.text(0.4 / s.W, (yc + 0.04) / H, it[1], fontsize=13, va="center")
    elif it[0] == "head":
        fig.text(0.1 / s.W, yc / H, it[1], fontsize=10, va="center", style="italic")
    elif it[0] == "row":
        _, lab, n, rec, wil, kind = it
        indent = 0.1 if kind == "main" or lab.startswith(("Main", "Passed", "Completed", "Complete", "First", "Pairs")) else 0.25
        fig.text(indent / s.W, yc / H, lab, fontsize=10, va="center")
        ya = yc - BOTTOM
        if kind == "main":
            for ax in axes:
                ax.add_patch(Rectangle((LO, ya - RH / 2), HI - LO, RH, color=s.SOFT, lw=0, zorder=0))
        for k, (ax, v) in enumerate(zip(axes, (rec, wil))):
            est, lo, hi = v
            ax.plot([lo, hi], [ya, ya], color=s.CI, lw=2.6, solid_capstyle="butt", zorder=3)
            assert LO < lo and hi < HI, v
            ax.plot([est], [ya], "o", ms=4.2 if kind != "main" else 5.4, color=s.INDIGO, zorder=4)
            fig.text((X0[k] + PW + VALW) / s.W, yc / H, f"+{est:.2f}", fontsize=9.6, va="center", ha="right",
                     color=s.INDIGO)
    y -= h
for k, ax in enumerate(axes):
    stubs[k].axvline(0, color=s.ZERO, lw=3.0, zorder=1)
    ax.axvline(ref[k], color="#C9CCE0", lw=2.2, zorder=1)
for x, col, name, kind in [(2.0, s.INDIGO, "Difference", "o"), (3.45, "#C9CCE0", "Main estimate", "|")]:
    if kind == "o":
        fig.add_artist(Line2D([x / s.W], [1 - 0.3 / H], marker="o", ms=5.6, color=col, lw=0))
    else:
        fig.add_artist(Line2D([x / s.W, x / s.W], [1 - 0.42 / H, 1 - 0.18 / H], color=col, lw=2.2))
    fig.text((x + 0.12) / s.W, 1 - 0.3 / H, name, fontsize=9.6, va="center")

s.save(fig, "Supplementary_Fig3")
