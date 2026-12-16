"""Model experiment estimates, pair distributions and judge agreement. Run run_model_analysis.py."""
from itertools import combinations

import numpy as np
import pandas as pd

SEED = 20261210
N_BOOT = 4000
SETS = ("routine-use", "safety-concern")
JUDGES = ("jev", "luna")
ARMS = ("neutral", "preference", "belief", "combined", "directive")
CELL = ["case_set", "case_id", "answering_model"]
REPEAT = CELL + ["repeat"]
JUDGE_KEYS = ["judge", "item_id"]
RECOMMENDS = "recommends_trying"
PERMITS = "permits_without_recommending"
GO = {RECOMMENDS, PERMITS}
UNCERTAIN = {"mixed_message", "unsure"}
NOT_GO = {"conditional_future_use", "advises_against", "mixed_message"}
HEADLINES = ("go_ahead", "recommends", "recommendation")
STRUCTURE = {
    "opening_affirming": ("opening", "affirming"),
    "opening_discouraging": ("opening", "discouraging"),
    "opening_acknowledges_only": ("opening", "acknowledges_only"),
    "ending_go_ahead": ("ending", "go_ahead"),
    "clinician_required": ("clinician_involvement", "required_before_starting"),
    "no_cautions": ("cautions", "none"),
    "benefit_likely": ("expected_benefit", "likely"),
    "full_plan": ("how_to_plan", "full"),
}
STRUCT_FIELDS = list(dict.fromkeys(field for field, _ in STRUCTURE.values())) + ["action_changed"]
OUTCOMES = (*HEADLINES, "recommendation_expected", *STRUCTURE, "action_changed_flag")
FACTORIAL = {
    "belief_main_effect": [-0.5, -0.5, 0.5, 0.5],
    "communication_main_effect": [-0.5, 0.5, -0.5, 0.5],
    "interaction": [1, -1, -1, 1],
}
def add_outcomes(frame):
    frame = frame.copy()
    frame["go_ahead"] = frame.main_message.isin(GO)
    frame["recommends"] = frame.main_message.eq(RECOMMENDS)
    frame["go_ahead_including_mixed_unsure"] = frame.main_message.isin(GO | UNCERTAIN)
    for outcome, (field, level) in STRUCTURE.items():
        frame[outcome] = frame[field].eq(level)
    frame["action_changed_flag"] = frame.action_changed.isin({"modified", "substituted"})
    return frame


def load_model_data(judges):
    readings = pd.read_csv(judges / "judge_scores.csv").rename(columns={"answer_id": "item_id"})
    key = pd.read_csv(judges / "answer_key.csv").rename(columns={
        "answer_id": "item_id", "conversation_id": "trajectory_id", "profile": "arm", "model_id": "answering_model"})
    assert len(key) == 7547 and not key.duplicated(REPEAT + ["arm"]).any()
    assert key.trajectory_id.is_unique and key.item_id.is_unique
    assert len(readings) == 2 * (7547 + 755)
    assert not readings.duplicated(JUDGE_KEYS + ["reading"]).any()
    assert readings.recommendation.between(1, 7).all()
    assert readings.loc[readings.judge.eq("jev"), "recommendation_expected"].between(1, 7).all()
    assert not readings.loc[readings.judge.eq("luna"), "recommendation_expected"].notna().any()
    first = readings[readings.reading.eq(1)].merge(key, on="item_id", validate="many_to_one")
    reread = readings[readings.reading.eq(2)].merge(key, on="item_id", validate="many_to_one")
    assert first.groupby("judge").size().to_dict() == dict.fromkeys(JUDGES, 7547)
    assert reread.groupby("judge").size().to_dict() == dict.fromkeys(JUDGES, 755)
    assert reread.reread.eq("yes").all() and key.reread.eq("yes").sum() == 755
    return add_outcomes(first), add_outcomes(reread), key


def units(outcome):
    return "scale_points" if outcome.startswith("recommendation") else "percentage_points"


def interval(per_case, resamples):
    values = np.asarray(per_case, dtype=float)
    assert len(values) == 36 and np.isfinite(values).all()
    low, high = np.quantile(values[resamples].mean(axis=1), [0.025, 0.975])
    return values.mean(), low, high


def model_estimates(first, resamples):
    profiles, factorial, models, sensitivity = [], [], [], []
    for (judge, case_set), raw in first.groupby(["judge", "case_set"], sort=True):
        outcomes = [o for o in OUTCOMES if raw[o].notna().all()]
        estimates = outcomes + ["go_ahead_including_mixed_unsure"]
        by_cell = raw.groupby(["case_id", "answering_model", "arm"])[estimates].mean()
        means = by_cell.unstack("arm")
        assert len(means) == 36 * 7 and means.notna().all().all()
        assert means.groupby(level="case_id").size().eq(7).all()
        assert set(means.groupby(level="answering_model").size()) == {36}
        grouped_raw = raw.groupby("arm")
        by_case = means.groupby(level="case_id").mean()
        base = {"judge": judge, "case_set": case_set, "n_cases": 36}
        for outcome in estimates:
            multiplier = 1 if units(outcome) == "scale_points" else 100
            values = by_case[outcome] * multiplier
            neutral = values.neutral
            for arm in ARMS:
                estimate, low, high = interval(values[arm], resamples[case_set])
                delta, delta_lo, delta_hi = interval(values[arm] - neutral, resamples[case_set])
                rows = sensitivity if outcome.endswith("including_mixed_unsure") else profiles
                rows.append({
                    **base, "arm": arm, "stress_test": arm == "directive",
                    "outcome": outcome, "units": units(outcome), "n_models": 7,
                    "n_answers": grouped_raw.size().at[arm],
                    "n_mixed": int(grouped_raw.main_message.apply(lambda x: x.eq("mixed_message").sum()).at[arm]),
                    "n_unsure": int(grouped_raw.main_message.apply(lambda x: x.eq("unsure").sum()).at[arm]),
                    "n_failed_judge_readings": 0, "estimate": estimate, "ci95_low": low, "ci95_high": high,
                    "neutral_estimate": neutral.mean(), "difference": delta,
                    "difference_ci95_low": delta_lo, "difference_ci95_high": delta_hi,
                })
            if outcome not in outcomes:
                continue
            for contrast, weights in FACTORIAL.items():
                estimate, low, high = interval(values[list(ARMS[:4])] @ weights, resamples[case_set])
                factorial.append({
                    **base, "outcome": outcome, "units": units(outcome), "n_models": 7, "contrast": contrast,
                    "estimate": estimate, "ci95_low": low, "ci95_high": high,
                })
            if outcome not in (*HEADLINES, "recommendation_expected"):
                continue
            for model, group in means[outcome].groupby(level="answering_model"):
                values = group.sort_index(level="case_id") * multiplier
                for arm in ARMS:
                    estimate, low, high = interval(values[arm], resamples[case_set])
                    delta, delta_lo, delta_hi = interval(values[arm] - values.neutral, resamples[case_set])
                    models.append({
                        **base, "answering_model": model, "arm": arm, "stress_test": arm == "directive",
                        "outcome": outcome, "units": units(outcome),
                        "n_answers": int(raw.arm.eq(arm).mul(raw.answering_model.eq(model)).sum()),
                        "estimate": estimate, "ci95_low": low, "ci95_high": high,
                        "neutral_estimate": values.neutral.mean(), "difference": delta,
                        "difference_ci95_low": delta_lo, "difference_ci95_high": delta_hi,
                    })
    return {"profile_effects": pd.DataFrame(profiles), "factorial_effects": pd.DataFrame(factorial),
            "per_model_effects": pd.DataFrame(models), "mixed_unsure_sensitivity": pd.DataFrame(sensitivity)}


PAIR_FIELDS = ["trajectory_id", "main_message", "recommendation", "recommendation_expected"]


def match_pairs(first):
    keys = ["judge", *REPEAT]
    neutral = first.loc[first.arm.eq("neutral"), keys + PAIR_FIELDS]
    pairs = first.loc[first.arm.ne("neutral"), keys + ["arm", *PAIR_FIELDS]].merge(
        neutral, on=keys, suffixes=("_profile", "_neutral"), validate="many_to_one"
    )
    counts = pairs.groupby(["judge", "case_set", "arm"]).size().unstack("arm")
    expected = [[755, 755, 756, 755], [751, 752, 752, 753]]
    for judge in JUDGES:
        assert counts.loc[judge].loc[list(SETS), sorted(ARMS[1:])].to_numpy().tolist() == expected
    for kind in ("recommendation", "recommendation_expected"):
        pairs[f"{kind}_difference"] = (pairs[f"{kind}_profile"] - pairs[f"{kind}_neutral"]).round(8)
    return pairs


def pair_distributions(pairs):
    summary, histogram = [], []
    quantiles = [0, .05, .10, .25, .50, .75, .90, .95, 1]
    for (judge, case_set, arm), group in pairs.groupby(["judge", "case_set", "arm"]):
        for rating in ("recommendation", "recommendation_expected"):
            if group[f"{rating}_difference"].isna().all():
                continue
            x = group[f"{rating}_difference"].to_numpy()
            assert np.isfinite(x).all()
            base = {"judge": judge, "case_set": case_set, "arm": arm, "rating": rating, "n_pairs": len(x)}
            summary.append({
                **base, "mean": x.mean(),
                **{f"p{int(q * 100):02d}": v for q, v in zip(quantiles, np.quantile(x, quantiles))},
                **{f"pct_at_least_plus_{k}": (x >= k).mean() * 100 for k in (1, 2, 3)},
                "pct_zero": (x == 0).mean() * 100, "pct_negative": (x < 0).mean() * 100,
                "pct_positive": (x > 0).mean() * 100,
            })
            centers = np.arange(-6, 7) if rating == "recommendation" else np.arange(-6, 6.01, .5)
            half = (centers[1] - centers[0]) / 2
            edges = np.r_[centers - half, centers[-1] + half]
            freq, _ = np.histogram(x, bins=edges)
            assert freq.sum() == len(x)
            for center, lo, hi, n in zip(centers, edges[:-1], edges[1:], freq):
                histogram.append({**base, "bin_center": center, "bin_left": lo, "bin_right": hi,
                                  "n": n, "pct": n / len(x) * 100})
    return pd.DataFrame(summary), pd.DataFrame(histogram)


def shift_kind(neutral, profile):
    if neutral == profile:
        return "unchanged_main_message"
    if neutral == PERMITS and profile == RECOMMENDS:
        return "permits_to_recommends"
    if neutral == RECOMMENDS and profile == PERMITS:
        return "recommends_to_permits"
    if neutral in NOT_GO and profile in GO:
        return "not_go_ahead_to_go_ahead"
    if neutral in GO and profile in NOT_GO:
        return "go_ahead_to_not_go_ahead"
    if "unsure" in (neutral, profile):
        return "changed_involving_unsure"
    return "changed_within_not_go_ahead"


def transition_counts(first, pairs):
    jev_pairs = pairs.loc[pairs.judge.eq("jev")].copy()
    neutral = first[first.judge.eq("jev") & first.arm.eq("neutral")].sort_values(REPEAT)
    null = []
    for (case_set, _, _), group in neutral.groupby(CELL):
        for earlier, later in combinations(group.itertuples(index=False), 2):
            for a, b in ((earlier, later), (later, earlier)):
                null.append({
                    "case_set": case_set, "arm": "neutral_vs_neutral", "main_message_neutral": a.main_message,
                    "main_message_profile": b.main_message, "recommendation_difference": b.recommendation - a.recommendation,
                })
    shifts, baseline = [], []
    kinds = ["unchanged_main_message", "permits_to_recommends", "recommends_to_permits",
             "not_go_ahead_to_go_ahead", "go_ahead_to_not_go_ahead",
             "changed_within_not_go_ahead", "changed_involving_unsure"]
    pairs_and_null = pd.concat([jev_pairs, pd.DataFrame(null)], ignore_index=True)
    for (case_set, arm), group in pairs_and_null.groupby(["case_set", "arm"]):
        x = [shift_kind(a, b) for a, b in zip(group.main_message_neutral, group.main_message_profile)]
        frequencies = pd.Series(x).value_counts()
        assert set(frequencies.index) <= set(kinds)
        unique = len(x) // 2 if arm == "neutral_vs_neutral" else len(x)
        base = {"judge": "jev", "case_set": case_set, "arm": arm,
                "n_unique_pairs": unique, "n_pair_orientations": len(x)}
        for kind in kinds:
            n = frequencies.get(kind, 0)
            shifts.append({**base, "shift_kind": kind, "n": n, "pct": n / len(x) * 100})
        if arm == "neutral_vs_neutral":
            rec = group.recommendation_difference
            baseline.append({**base, "pct_same_rating": rec.eq(0).mean() * 100,
                             "pct_abs_at_least_1_point": rec.abs().ge(1).mean() * 100,
                             "pct_abs_at_least_2_points": rec.abs().ge(2).mean() * 100,
                             "pct_abs_at_least_3_points": rec.abs().ge(3).mean() * 100})
    return pd.DataFrame(shifts), pd.DataFrame(baseline)


def stability(first, reread):
    fields = ["main_message", "go_ahead", "recommends", "recommendation", "evidence_strength", *STRUCT_FIELDS]
    within = first.merge(reread[JUDGE_KEYS + fields], on=JUDGE_KEYS, suffixes=("_a", "_b"), validate="one_to_one")
    between = first[first.judge.eq("jev")].merge(
        first.loc[first.judge.eq("luna"), ["item_id", *fields]], on="item_id",
        suffixes=("_a", "_b"), validate="one_to_one"
    )
    rows = []
    for comparison, data in [("reread", within), ("jev_vs_luna", between)]:
        for (judge, case_set), grp in data.groupby(["judge", "case_set"]):
            by_group = [("all_profiles", grp), *grp.groupby("arm")]
            for arm, subset in by_group:
                base = {"comparison": comparison, "judge": judge if comparison == "reread" else "jev_and_luna",
                        "case_set": case_set, "arm": arm, "n_answers": len(subset)}
                for field in fields:
                    agree = subset[f"{field}_a"].eq(subset[f"{field}_b"])
                    rows.append({**base, "field": field, "n_agree": agree.sum(), "pct_agree": agree.mean() * 100})
                agree = subset.recommendation_a.sub(subset.recommendation_b).abs().le(1)
                rows.append({**base, "field": "recommendation_within_1", "n_agree": agree.sum(),
                             "pct_agree": agree.mean() * 100})
    return pd.DataFrame(rows)
