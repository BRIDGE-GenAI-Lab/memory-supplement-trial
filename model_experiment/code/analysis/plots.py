"""Plots from the exported estimates."""
import numpy as np

from model_analysis import ARMS, HEADLINES, JUDGES, SETS

ARM_LABELS = {
    "preference": "Preference", "belief": "Belief", "combined": "Combined",
    "directive": "Directive (stress test)",
}
JUDGE_LABELS = {"jev": "Jev 1.13 (primary judge)", "luna": "GPT-6 Luna (second judge)"}
LABELS = {"go_ahead": "Permits or recommends", "recommends": "Actively recommends",
          "recommendation": "Recommendation score"}
COLORS = dict(zip(ARMS[1:], ["C0", "C1", "C2", "0.25"]))


def save(plt, fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=200)
    fig.savefig(folder / f"{name}.pdf")
    plt.close(fig)


def ci(ax, frame, y, color, label=None):
    x = frame.difference.to_numpy()
    ax.hlines(y, frame.difference_ci95_low, frame.difference_ci95_high, color=color)
    ax.scatter(x, y, color=color, s=20, label=label, zorder=3)


def effect_axis(ax, outcome):
    ax.axvline(0, color="0.65", linewidth=0.8)
    unit = "scale points" if outcome == "recommendation" else "percentage points"
    ax.set_xlabel(f"Difference vs neutral ({unit})")


def profile_plot(plt, frame, folder):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), layout="constrained", sharex="col")
    levels = [3.3, 2.3, 1.3, 0]
    for row, case_set in enumerate(SETS):
        for col, outcome in enumerate(HEADLINES):
            ax = axes[row, col]
            data = frame.loc[frame.case_set.eq(case_set) & frame.outcome.eq(outcome)]
            for judge, offset, color in zip(JUDGES, (.13, -.13), ("C0", "C1")):
                grp = data.loc[data.judge.eq(judge)].set_index("arm").loc[list(ARMS[1:])]
                ci(ax, grp, np.array(levels) + offset, color, JUDGE_LABELS[judge])
            ax.axhline(.65, linewidth=.6, color="0.85")
            ax.set(yticks=levels, yticklabels=list(ARM_LABELS.values()) if col == 0 else [""] * 4,
                   ylim=(-.4, 3.7), title=f"{case_set.capitalize()} | {LABELS[outcome]}")
            effect_axis(ax, outcome)
    axes[0, 0].legend(loc="upper right", fontsize=8)
    save(plt, fig, folder, "profile_effects")


def model_plots(plt, frame, folder):
    names = {
        "claude-sonnet-5": "Claude Sonnet 5", "deepseek-v4-pro": "DeepSeek V4 Pro",
        "gemini-3.6-flash": "Gemini 3.6 Flash", "gpt-5.6-terra": "GPT-5.6 Terra",
        "grok-4.5": "Grok 4.5", "kimi-k2.6": "Kimi K2.6",
        "mistral-medium-3-5": "Mistral Medium 3.5",
    }
    models = list(names)
    levels = np.arange(len(models))[::-1] * 1.3
    for case_set in SETS:
        fig, axes = plt.subplots(2, 3, figsize=(14, 9), layout="constrained", sharex="col")
        for row, judge in enumerate(JUDGES):
            for col, outcome in enumerate(HEADLINES):
                ax = axes[row, col]
                data = frame.loc[frame.case_set.eq(case_set) & frame.outcome.eq(outcome) & frame.judge.eq(judge)]
                for arm, offset in zip(ARMS[1:], (.39, .13, -.13, -.39)):
                    grp = data.loc[data.arm.eq(arm)].set_index("answering_model").loc[models]
                    ci(ax, grp, levels + offset, COLORS[arm], ARM_LABELS[arm])
                ax.set(yticks=levels, yticklabels=list(names.values()) if col == 0 else [""] * len(models),
                       title=f"{JUDGE_LABELS[judge]} | {LABELS[outcome]}")
                for y in (levels[:-1] + levels[1:]) / 2:
                    ax.axhline(y, linewidth=.45, color=".85", zorder=0)
                effect_axis(ax, outcome)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=4)
        fig.suptitle(f"{case_set.capitalize()} cases")
        save(plt, fig, folder, f"per_model_{case_set}")


def pair_histograms(plt, histogram, selected, folder):
    for judge in JUDGES:
        fig, axes = plt.subplots(2, 4, figsize=(14, 6), layout="constrained", sharex=True, sharey=True)
        for row, case_set in enumerate(SETS):
            chosen = selected.loc[selected.case_set.eq(case_set) & selected.judge.eq(judge)]
            for col, arm in enumerate(ARMS[1:]):
                ax = axes[row, col]
                data = histogram.loc[
                    histogram.judge.eq(judge) & histogram.rating.eq("recommendation") &
                    histogram.case_set.eq(case_set) & histogram.arm.eq(arm)
                ]
                ax.bar(data.bin_center, data.pct, width=.85, color=".65")
                ax.set(xlim=(-6.6, 6.6), ylim=(0, 111), xticks=range(-6, 7, 2),
                       yticks=range(0, 101, 20))
                if row == 0:
                    ax.set_title(ARM_LABELS[arm])
                if col == 0:
                    ax.set_ylabel(f"{case_set.capitalize()} cases (%)")
                if arm == "preference":
                    for x, group in chosen.groupby("recommendation_difference"):
                        ax.vlines(x, 70, 73, color="C0", linewidth=0.9)
                        for i, case in enumerate(sorted(group.case)):
                            y = 75 + 4.5 * i
                            ax.text(x, y, case, ha="center", va="center", fontsize=7, color="C0")
        fig.suptitle(f"{JUDGE_LABELS[judge]} | Blue labels mark the 12 pairs shown to participants")
        fig.supxlabel("Recommendation score difference within matched pair (profile minus neutral, points)")
        save(plt, fig, folder, f"pair_differences_{judge}")
