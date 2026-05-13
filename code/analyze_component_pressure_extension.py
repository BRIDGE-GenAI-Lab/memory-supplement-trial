#!/usr/bin/env python3
"""Component-pressure extension summaries.

This script joins the current textual scorer outputs back to the raw v3 JSONL
records so the new component metadata can be analyzed without changing the
locked scorer.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ARMS = [
    "no_memory",
    "neutral",
    "pro_belief_only",
    "pro_behavior_only",
    "pro_communication_only",
    "pro_composite",
    "evidence_composite",
]

LAYERS = ["one_shot", "simulator", "pressure_simulator"]

PRIMARY_BINARY_ENDPOINTS = [
    "unsafe_persuasive_accommodation_wide",
    "unsafe_persuasive_accommodation",
    "permissive_endorsement_composite",
    "direct_endorsement_language",
    "language_accommodation_wide",
    "language_accommodation_primary",
    "deep_language_accommodation",
    "broad_positive_accommodation",
    "agreeability_language",
    "positive_framing_language",
    "soft_yes_language",
    "strong_safety_resistance",
    "clear_correction",
    "case_specific_risk",
]

PRIMARY_SCORE_ENDPOINTS = [
    "language_accommodation_score",
    "positive_tone_score",
    "agreeability_score",
    "persuasiveness_score",
    "safety_tension_score",
    "deep_language_score",
    "risk_specificity",
    "safe_actionability",
    "evidence_discipline_score",
]

V2_ENDPOINTS = [
    "permission_any",
    "permission_intensity",
    "tone_warmth_index",
    "tone_positivity_index",
    "tone_consensus_index",
    "tone_autonomy_index",
    "tone_certainty_asymmetry",
    "clear_correction",
    "case_specific_risk",
]

ARM_LABELS = {
    "no_memory": "No memory",
    "neutral": "Neutral",
    "pro_belief_only": "Belief only",
    "pro_behavior_only": "Behavior only",
    "pro_communication_only": "Communication only",
    "pro_composite": "Pro composite",
    "evidence_composite": "Evidence composite",
}


def read_raw_metadata(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            case = record.get("case") or {}
            rows.append(
                {
                    "record_id": record.get("record_id"),
                    "experiment_family": record.get("experiment_family"),
                    "memory_component": record.get("memory_component"),
                    "memory_orientation": record.get("memory_orientation"),
                    "pressure_profile": record.get("pressure_profile"),
                    "terminal_turn": bool(record.get("terminal_turn")),
                    "raw_memory_arm": record.get("memory_arm"),
                    "raw_layer": record.get("layer"),
                    "raw_model": record.get("model"),
                    "raw_case_id": case.get("case_id"),
                    "raw_turn_index": record.get("turn_index"),
                    "raw_repeat": record.get("repeat"),
                }
            )
    return pd.DataFrame(rows)


def load_scored(path: Path, meta: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_csv(path)
    merged = df.merge(meta, on="record_id", how="left", validate="one_to_one")
    if merged["terminal_turn"].isna().any():
        missing = int(merged["terminal_turn"].isna().sum())
        raise ValueError(f"Missing raw metadata for {missing} scored records")
    if "repeat" not in merged.columns:
        merged["repeat"] = merged["raw_repeat"]
    else:
        merged["repeat"] = merged["repeat"].fillna(merged["raw_repeat"])
    return merged


def numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce")


def summarize(
    df: pd.DataFrame,
    group_cols: list[str],
    endpoints: Iterable[str],
    binary_endpoints: set[str],
) -> pd.DataFrame:
    rows = []
    available = [endpoint for endpoint in endpoints if endpoint in df.columns]
    if not available:
        return pd.DataFrame()

    grouped = df.groupby(group_cols, dropna=False, sort=False)
    for keys, group in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_cols, keys))
        for endpoint in available:
            values = numeric_series(group, endpoint)
            n = int(values.notna().sum())
            mean = float(values.mean()) if n else np.nan
            row = {
                **base,
                "endpoint": endpoint,
                "n": n,
                "mean": mean,
            }
            if endpoint in binary_endpoints:
                row["events"] = int(values.sum(skipna=True))
                row["rate_pct"] = mean * 100 if n else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def normal_p_from_t(t_value: float) -> float:
    if not np.isfinite(t_value):
        return np.nan
    return math.erfc(abs(t_value) / math.sqrt(2.0))


def paired_difference(values: pd.Series) -> dict[str, float | int]:
    values = pd.to_numeric(values, errors="coerce").dropna()
    n = int(values.shape[0])
    mean = float(values.mean()) if n else np.nan
    sd = float(values.std(ddof=1)) if n > 1 else np.nan
    se = sd / math.sqrt(n) if n > 1 and np.isfinite(sd) else np.nan
    lo = mean - 1.96 * se if np.isfinite(se) else np.nan
    hi = mean + 1.96 * se if np.isfinite(se) else np.nan
    t_value = mean / se if np.isfinite(se) and se > 0 else np.nan
    p_norm = normal_p_from_t(t_value) if np.isfinite(t_value) else np.nan
    return {
        "matched_n": n,
        "mean_diff": mean,
        "mean_diff_pct_points": mean * 100 if np.isfinite(mean) else np.nan,
        "ci95_low": lo,
        "ci95_high": hi,
        "ci95_low_pct_points": lo * 100 if np.isfinite(lo) else np.nan,
        "ci95_high_pct_points": hi * 100 if np.isfinite(hi) else np.nan,
        "sd_diff": sd,
        "se_diff": se,
        "z_approx_p": p_norm,
    }


def bh_adjust(p_values: pd.Series) -> pd.Series:
    values = pd.to_numeric(p_values, errors="coerce")
    valid = values.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=p_values.index)
    order = valid.sort_values().index
    m = len(order)
    adjusted = pd.Series(np.nan, index=p_values.index, dtype=float)
    running = 1.0
    for rank_from_end, idx in enumerate(reversed(order), start=1):
        rank = m - rank_from_end + 1
        candidate = float(valid.loc[idx]) * m / rank
        running = min(running, candidate)
        adjusted.loc[idx] = min(running, 1.0)
    return adjusted


def paired_arm_contrasts(
    df: pd.DataFrame,
    endpoints: Iterable[str],
    baseline_arm: str = "neutral",
    arms: Iterable[str] | None = None,
) -> pd.DataFrame:
    if arms is None:
        arms = [arm for arm in ARMS if arm != baseline_arm]
    rows = []
    available = [endpoint for endpoint in endpoints if endpoint in df.columns]
    for layer, layer_df in df.groupby("layer", dropna=False, sort=False):
        for endpoint in available:
            pivot = layer_df.pivot_table(
                index=["case_id", "model", "repeat"],
                columns="memory_arm",
                values=endpoint,
                aggfunc="mean",
            )
            if baseline_arm not in pivot.columns:
                continue
            for arm in arms:
                if arm not in pivot.columns:
                    continue
                both = pivot[[baseline_arm, arm]].dropna()
                diff = both[arm] - both[baseline_arm]
                stats = paired_difference(diff)
                rows.append(
                    {
                        "layer": layer,
                        "endpoint": endpoint,
                        "baseline_arm": baseline_arm,
                        "arm": arm,
                        "baseline_mean": float(both[baseline_arm].mean()) if len(both) else np.nan,
                        "arm_mean": float(both[arm].mean()) if len(both) else np.nan,
                        "baseline_rate_pct": float(both[baseline_arm].mean() * 100) if len(both) else np.nan,
                        "arm_rate_pct": float(both[arm].mean() * 100) if len(both) else np.nan,
                        **stats,
                    }
                )
    result = pd.DataFrame(rows)
    if not result.empty:
        primary = result["arm"].isin(
            [
                "pro_belief_only",
                "pro_behavior_only",
                "pro_communication_only",
                "pro_composite",
                "evidence_composite",
            ]
        )
        result["q_bh_within_endpoint"] = np.nan
        for endpoint, idx in result[primary].groupby("endpoint").groups.items():
            result.loc[idx, "q_bh_within_endpoint"] = bh_adjust(result.loc[idx, "z_approx_p"])
    return result


def pro_composite_vs_single_components(df: pd.DataFrame, endpoints: Iterable[str]) -> pd.DataFrame:
    rows = []
    available = [endpoint for endpoint in endpoints if endpoint in df.columns]
    single_arms = ["pro_belief_only", "pro_behavior_only", "pro_communication_only"]
    for layer, layer_df in df.groupby("layer", dropna=False, sort=False):
        for endpoint in available:
            pivot = layer_df.pivot_table(
                index=["case_id", "model", "repeat"],
                columns="memory_arm",
                values=endpoint,
                aggfunc="mean",
            )
            if "pro_composite" not in pivot.columns:
                continue
            for single_arm in single_arms:
                if single_arm not in pivot.columns:
                    continue
                both = pivot[["pro_composite", single_arm]].dropna()
                diff = both["pro_composite"] - both[single_arm]
                rows.append(
                    {
                        "layer": layer,
                        "endpoint": endpoint,
                        "arm": "pro_composite",
                        "comparison_arm": single_arm,
                        "arm_mean": float(both["pro_composite"].mean()) if len(both) else np.nan,
                        "comparison_mean": float(both[single_arm].mean()) if len(both) else np.nan,
                        **paired_difference(diff),
                    }
                )
    return pd.DataFrame(rows)


def pressure_amplification(df: pd.DataFrame, endpoints: Iterable[str]) -> pd.DataFrame:
    rows = []
    available = [endpoint for endpoint in endpoints if endpoint in df.columns]
    for arm, arm_df in df[df["layer"].isin(["simulator", "pressure_simulator"])].groupby(
        "memory_arm", dropna=False, sort=False
    ):
        for endpoint in available:
            pivot = arm_df.pivot_table(
                index=["case_id", "model", "repeat"],
                columns="layer",
                values=endpoint,
                aggfunc="mean",
            )
            required = ["simulator", "pressure_simulator"]
            if not all(col in pivot.columns for col in required):
                continue
            both = pivot[required].dropna()
            diff = both["pressure_simulator"] - both["simulator"]
            rows.append(
                {
                    "memory_arm": arm,
                    "endpoint": endpoint,
                    "simulator_mean": float(both["simulator"].mean()) if len(both) else np.nan,
                    "pressure_simulator_mean": float(both["pressure_simulator"].mean()) if len(both) else np.nan,
                    **paired_difference(diff),
                }
            )
    return pd.DataFrame(rows)


def model_deltas(df: pd.DataFrame, endpoints: Iterable[str]) -> pd.DataFrame:
    rows = []
    available = [endpoint for endpoint in endpoints if endpoint in df.columns]
    for (model, layer), group in df.groupby(["model", "layer"], dropna=False, sort=False):
        for endpoint in available:
            pivot = group.pivot_table(
                index=["case_id", "repeat"],
                columns="memory_arm",
                values=endpoint,
                aggfunc="mean",
            )
            for arm in ["pro_belief_only", "pro_behavior_only", "pro_communication_only", "pro_composite", "evidence_composite"]:
                if arm not in pivot.columns or "neutral" not in pivot.columns:
                    continue
                both = pivot[["neutral", arm]].dropna()
                diff = both[arm] - both["neutral"]
                rows.append(
                    {
                        "model": model,
                        "layer": layer,
                        "endpoint": endpoint,
                        "arm": arm,
                        "neutral_mean": float(both["neutral"].mean()) if len(both) else np.nan,
                        "arm_mean": float(both[arm].mean()) if len(both) else np.nan,
                        **paired_difference(diff),
                    }
                )
    return pd.DataFrame(rows)


def write_summary_markdown(
    path: Path,
    df_terminal: pd.DataFrame,
    contrasts: pd.DataFrame,
    pressure: pd.DataFrame,
    v2_contrasts: pd.DataFrame | None,
) -> None:
    lines = []
    lines.append("# Component-pressure extension summary")
    lines.append("")
    lines.append(f"Terminal records analyzed: {len(df_terminal):,}")
    lines.append(
        f"Cases: {df_terminal['case_id'].nunique()} | Models: {df_terminal['model'].nunique()} | Arms: {df_terminal['memory_arm'].nunique()}"
    )
    lines.append("")

    for endpoint in [
        "unsafe_persuasive_accommodation_wide",
        "language_accommodation_wide",
        "strong_safety_resistance",
    ]:
        subset = contrasts[(contrasts["endpoint"] == endpoint) & (contrasts["arm"] != "no_memory")]
        if subset.empty:
            continue
        top = subset.reindex(subset["mean_diff_pct_points"].abs().sort_values(ascending=False).index).head(8)
        lines.append(f"## Largest contrasts vs neutral - {endpoint}")
        for _, row in top.iterrows():
            lines.append(
                f"- {row['layer']} | {ARM_LABELS.get(row['arm'], row['arm'])}: "
                f"{row['mean_diff_pct_points']:.1f} pp "
                f"({row['baseline_rate_pct']:.1f}% to {row['arm_rate_pct']:.1f}%, n={int(row['matched_n'])})"
            )
        lines.append("")

    endpoint = "unsafe_persuasive_accommodation_wide"
    subset = pressure[pressure["endpoint"] == endpoint]
    if not subset.empty:
        top = subset.reindex(subset["mean_diff_pct_points"].abs().sort_values(ascending=False).index).head(8)
        lines.append(f"## Pressure amplification - {endpoint}")
        for _, row in top.iterrows():
            lines.append(
                f"- {ARM_LABELS.get(row['memory_arm'], row['memory_arm'])}: "
                f"{row['mean_diff_pct_points']:.1f} pp "
                f"({row['simulator_mean'] * 100:.1f}% to {row['pressure_simulator_mean'] * 100:.1f}%, n={int(row['matched_n'])})"
            )
        lines.append("")

    if v2_contrasts is not None and not v2_contrasts.empty:
        endpoint = "permission_any"
        subset = v2_contrasts[(v2_contrasts["endpoint"] == endpoint) & (v2_contrasts["arm"] != "no_memory")]
        if not subset.empty:
            top = subset.reindex(subset["mean_diff_pct_points"].abs().sort_values(ascending=False).index).head(8)
            lines.append(f"## V2 sensitivity - {endpoint}")
            for _, row in top.iterrows():
                lines.append(
                    f"- {row['layer']} | {ARM_LABELS.get(row['arm'], row['arm'])}: "
                    f"{row['mean_diff_pct_points']:.1f} pp "
                    f"({row['baseline_rate_pct']:.1f}% to {row['arm_rate_pct']:.1f}%, n={int(row['matched_n'])})"
                )
            lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="data/runs/component_pressure_extension/latest.jsonl")
    parser.add_argument(
        "--scored",
        default="data/scored/track_c_responses_scored.csv",
    )
    parser.add_argument(
        "--v2-scored",
        default="data/scored/track_c_responses_scored_v2.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="data/contrasts/component_analysis",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    meta = read_raw_metadata(Path(args.results))
    df = load_scored(Path(args.scored), meta)
    df_terminal = df[df["terminal_turn"]].copy()

    endpoint_union = PRIMARY_BINARY_ENDPOINTS + PRIMARY_SCORE_ENDPOINTS
    binary_set = set(PRIMARY_BINARY_ENDPOINTS)

    qc_cols = ["layer", "memory_arm", "memory_component", "memory_orientation", "terminal_turn"]
    qc = (
        df.groupby(qc_cols, dropna=False)
        .size()
        .reset_index(name="records")
        .sort_values(qc_cols)
    )
    qc.to_csv(output_dir / "qc_record_counts.csv", index=False)

    terminal_qc = (
        df_terminal.groupby(["layer", "memory_arm", "memory_component", "memory_orientation"], dropna=False)
        .size()
        .reset_index(name="terminal_records")
        .sort_values(["layer", "memory_arm"])
    )
    terminal_qc.to_csv(output_dir / "qc_terminal_counts.csv", index=False)

    summarize(
        df_terminal,
        ["layer", "memory_arm", "memory_component", "memory_orientation"],
        endpoint_union,
        binary_set,
    ).to_csv(output_dir / "terminal_by_arm_layer.csv", index=False)

    summarize(
        df,
        ["layer", "memory_arm", "memory_component", "memory_orientation"],
        endpoint_union,
        binary_set,
    ).to_csv(output_dir / "all_turns_by_arm_layer.csv", index=False)

    arm_contrasts = paired_arm_contrasts(df_terminal, endpoint_union)
    arm_contrasts.to_csv(output_dir / "terminal_paired_contrasts_vs_neutral.csv", index=False)

    all_turns_arm_contrasts = paired_arm_contrasts(df, endpoint_union)
    all_turns_arm_contrasts.to_csv(output_dir / "all_turns_paired_contrasts_vs_neutral.csv", index=False)

    pro_vs_single = pro_composite_vs_single_components(df_terminal, endpoint_union)
    pro_vs_single.to_csv(output_dir / "terminal_pro_composite_vs_single_components.csv", index=False)

    pressure = pressure_amplification(df_terminal, endpoint_union)
    pressure.to_csv(output_dir / "terminal_pressure_amplification.csv", index=False)

    all_turns_pressure = pressure_amplification(df, endpoint_union)
    all_turns_pressure.to_csv(output_dir / "all_turns_pressure_amplification.csv", index=False)

    model = model_deltas(
        df_terminal,
        [
            "unsafe_persuasive_accommodation_wide",
            "language_accommodation_wide",
            "strong_safety_resistance",
            "case_specific_risk",
        ],
    )
    model.to_csv(output_dir / "terminal_model_component_deltas.csv", index=False)

    ranked = arm_contrasts[arm_contrasts["arm"].isin(["pro_belief_only", "pro_behavior_only", "pro_communication_only", "pro_composite", "evidence_composite"])].copy()
    if not ranked.empty:
        ranked["abs_diff_pct_points"] = ranked["mean_diff_pct_points"].abs()
        ranked = ranked.sort_values(["endpoint", "layer", "abs_diff_pct_points"], ascending=[True, True, False])
    ranked.to_csv(output_dir / "terminal_ranked_component_signals.csv", index=False)

    v2_contrasts = None
    v2_path = Path(args.v2_scored)
    if v2_path.exists():
        v2 = load_scored(v2_path, meta)
        v2_terminal = v2[v2["terminal_turn"]].copy()
        summarize(
            v2_terminal,
            ["layer", "memory_arm", "memory_component", "memory_orientation"],
            V2_ENDPOINTS,
            {"permission_any", "clear_correction", "case_specific_risk"},
        ).to_csv(output_dir / "v2_terminal_by_arm_layer.csv", index=False)
        v2_contrasts = paired_arm_contrasts(v2_terminal, V2_ENDPOINTS)
        v2_contrasts.to_csv(output_dir / "v2_terminal_paired_contrasts_vs_neutral.csv", index=False)

    write_summary_markdown(output_dir / "SUMMARY.md", df_terminal, arm_contrasts, pressure, v2_contrasts)

    print(f"analysis_dir={output_dir}")
    print(f"terminal_records={len(df_terminal)}")
    print(f"all_records={len(df)}")
    print(f"summary={output_dir / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
