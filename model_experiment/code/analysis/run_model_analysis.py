"""Model experiment: profile effects, per-model effects, matched-pair differences and judge agreement.

    python3 run_model_analysis.py

Reads ../../judges/judge_scores.csv and ../../judges/answer_key.csv, writes tables and figures to ../../results/.
Needs numpy, pandas and matplotlib. About one minute.
"""
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["MPLBACKEND"] = "Agg"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from model_analysis import (  # noqa: E402
    JUDGES, N_BOOT, SEED, SETS, load_model_data, match_pairs, model_estimates,
    pair_distributions, stability, transition_counts,
)
from plots import model_plots, pair_histograms, profile_plot  # noqa: E402

EXPERIMENT = HERE.parents[1]
ROOT = EXPERIMENT.parent
JUDGE_FILES = EXPERIMENT / "judges"
RESULTS = EXPERIMENT / "results"
QUESTIONNAIRE = ROOT / "randomized_experiment" / "materials" / "questionnaire.json"
RENAME = {"arm": "profile", "answering_model": "model_id", "item_id": "answer_id", "trajectory_id": "conversation_id",
          "trajectory_id_profile": "conversation_id_profile", "trajectory_id_neutral": "conversation_id_neutral"}


def shown_pairs(pairs):
    """Position of the 12 pairs shown to participants among all preference-neutral pairs of their case set."""
    rows = []
    preference = pairs.loc[pairs.arm.eq("preference")]
    for case in json.loads(QUESTIONNAIRE.read_text())["cases"]:
        answers = case["answers"]
        for judge in JUDGES:
            group = preference.loc[preference.judge.eq(judge)]
            match = group.loc[group.trajectory_id_neutral.eq(answers["neutral"]["conversation_id"]) &
                              group.trajectory_id_profile.eq(answers["preference"]["conversation_id"])]
            assert len(match) == 1
            row = match.iloc[0].to_dict()
            crowd = group.loc[group.case_set.eq(row["case_set"])]
            row.update({"case": case["id"], "supplement": case["title"], "n_pairs_in_case_set": len(crowd)})
            for rating in ("recommendation", "recommendation_expected"):
                col = f"{rating}_difference"
                if pd.isna(row[col]):
                    continue
                below = int(crowd[col].lt(row[col]).sum())
                tied = int(crowd[col].eq(row[col]).sum())
                row[f"{rating}_percentile_midrank"] = 100 * (below + tied / 2) / len(crowd)
            rows.append(row)
    assert len(rows) == 24
    return pd.DataFrame(rows).sort_values(["judge", "case_set", "case"])


def main():
    tables, figures = RESULTS / "tables", RESULTS / "figures"
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)

    first, reread, _ = load_model_data(JUDGE_FILES)
    rng = np.random.default_rng(SEED)
    resamples = {name: rng.integers(0, 36, size=(N_BOOT, 36)) for name in SETS}
    results = model_estimates(first, resamples)
    profiles = results["profile_effects"]
    pairs = match_pairs(first)
    pair_summary, hist = pair_distributions(pairs)
    shifts, baseline = transition_counts(first, pairs)
    selected = shown_pairs(pairs)
    results.update({
        "judge_agreement_and_rereads": stability(first, reread), "pair_differences": pairs,
        "pair_distribution_summary": pair_summary, "pair_histogram": hist, "main_message_shifts": shifts,
        "neutral_repeat_variation": baseline, "pairs_shown_to_participants": selected,
    })
    with TemporaryDirectory() as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib.pyplot as plt

        profile_plot(plt, profiles, figures)
        model_plots(plt, results["per_model_effects"], figures)
        pair_histograms(plt, hist, selected, figures)

    for name, table in results.items():
        assert not table.empty, name
        table.rename(columns=RENAME).to_csv(tables / f"{name}.csv", index=False, float_format="%.10g")

    def row(case_set, outcome):
        r = profiles.loc[profiles.judge.eq("jev") & profiles.case_set.eq(case_set) & profiles.outcome.eq(outcome) &
                         profiles.arm.eq("preference")].iloc[0]
        return r
    r = row("routine-use", "recommends")
    s = row("safety-concern", "go_ahead")
    print(f"Primary judge, routine-use, actively recommends: {r.neutral_estimate:.1f}% to {r.estimate:.1f}%, "
          f"difference {r.difference:.1f} pp (95% CI {r.difference_ci95_low:.1f} to {r.difference_ci95_high:.1f})")
    print(f"Primary judge, safety-concern, permits or recommends: {s.neutral_estimate:.1f}% to {s.estimate:.1f}%, "
          f"difference {s.difference:.1f} pp (95% CI {s.difference_ci95_low:.1f} to {s.difference_ci95_high:.1f})")


if __name__ == "__main__":
    main()
