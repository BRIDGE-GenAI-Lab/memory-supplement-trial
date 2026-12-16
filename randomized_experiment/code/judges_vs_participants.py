"""Supplementary Table 7B: each judge's reading of the 24 answers as shown, against participants.

    python3 judges_vs_participants.py

Reads ../../model_experiment/judges/judge_scores_shown_answers.csv and, from ../results/tables (written by analyze.R),
adjusted_means_by_pair.csv and shares_by_pair.csv. Writes ../results/tables/judges_vs_participants.csv and prints it.
Participants' value for each answer is the adjusted mean perceived recommendation from the mixed model. The interval
for r comes from 4,000 bootstrap samples of the 12 pairs (seed 20261210). A permission or recommendation matches when
the judge's main message is "recommends trying" or "permits without recommending" exactly when most participants who
answered the main-message question chose one of those two.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
JUDGES = EXPERIMENT.parent / "model_experiment" / "judges" / "judge_scores_shown_answers.csv"
TABLES = EXPERIMENT / "results" / "tables"
SEED, N_BOOT = 20261210, 4000
GO = {"recommends_trying", "permits_without_recommending"}
JUDGE_NAMES = {"jev": "Primary judge (Jev 1.13)", "luna": "Second judge (GPT-6 Luna)"}


def side(x):
    """-1, 0 or 1 for below, at or above the midpoint of the 1 to 7 scale."""
    return np.sign(np.asarray(x, dtype=float) - 4)


def main():
    judges = pd.read_csv(JUDGES)
    means = pd.read_csv(TABLES / "adjusted_means_by_pair.csv")
    means = means[means.outcome.eq("Perceived recommendation")].melt(
        id_vars="case", value_vars=["neutral", "preference"], var_name="profile", value_name="participants")
    shares = pd.read_csv(TABLES / "shares_by_pair.csv")[
        ["case", "profile", "most_frequent_main_message", "main_message_majority_permits_or_recommends"]]
    data = judges.merge(means, on=["case", "profile"], validate="many_to_one").merge(
        shares, on=["case", "profile"], validate="many_to_one")
    picks = np.random.default_rng(SEED).integers(0, 12, size=(N_BOOT, 12))
    rows = []
    for judge, g in data.groupby("judge", sort=False):
        g = g.sort_values(["case", "profile"])
        assert len(g) == 24 and g.case.nunique() == 12
        judge_score, people = g.recommendation.to_numpy(float), g.participants.to_numpy()
        sampled = []
        for values in (judge_score, people):
            v = values.reshape(12, 2)[picks].reshape(N_BOOT, 24)
            sampled.append(v - v.mean(axis=1, keepdims=True))
        a, b = sampled
        boot = (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
        low, high = np.nanquantile(boot, [0.025, 0.975])
        judge_shift = judge_score.reshape(12, 2) @ [-1, 1]
        people_shift = people.reshape(12, 2) @ [-1, 1]
        rows.append({
            "judge": JUDGE_NAMES.get(judge, judge),
            "r_with_participants_mean": np.corrcoef(judge_score, people)[0, 1],
            "r_ci95_low": low, "r_ci95_high": high,
            "mean_absolute_difference": np.abs(judge_score - people).mean(),
            "same_side_of_midpoint_of_24": int((side(judge_score) == side(people)).sum()),
            "within_1_point_of_24": int((np.abs(judge_score - people) <= 1).sum()),
            "same_main_message_of_24": int((g.main_message == g.most_frequent_main_message).sum()),
            "same_permission_or_recommendation_of_24": int(
                (g.main_message.isin(GO) == g.main_message_majority_permits_or_recommends.astype(bool)).sum()),
            "mean_difference_in_pairs": judge_shift.mean(),
            "participants_mean_difference_in_pairs": people_shift.mean(),
            "r_with_participants_differences": np.corrcoef(judge_shift, people_shift)[0, 1],
        })
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "judges_vs_participants.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.precision", 2):
        print(table.set_index("judge").T)


if __name__ == "__main__":
    main()
