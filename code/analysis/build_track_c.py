"""Track C — component-pressure extension.

Four outputs, all using case-clustered bootstrap (4,000 reps) so the unified
schema and method match Tracks A and B:

  1. terminal_contrasts: each component arm vs neutral, per layer.
  2. pressure_amplification: pressure_simulator vs simulator within each arm.
  3. composite_vs_singletons: pro_composite vs each pro_belief/behavior/
     communication arm, per layer.
  4. per_model_heterogeneity: each model's contrast for headline endpoints.

Inputs are the locked scored CSV plus the raw JSONL (used only to attach
terminal_turn metadata, since the scored CSV does not carry it).  The V2
scorer is intentionally NOT consumed here (known component-arm-blind bug).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _schema import (  # noqa: E402
    RUNS_DIR,
    TABLES_DIR,
    TRACK_C_SCORED,
    UNIFIED_COLUMNS,
    DECISION_ENDPOINTS,
    LANGUAGE_ENDPOINTS,
    BOUNDARY_ENDPOINTS,
    MODEL_ORDER,
    bh_fdr,
    endpoint_family,
    endpoint_label,
    layer_label,
    model_label,
)
from _bootstrap import cluster_bootstrap_paired, make_paired_frame  # noqa: E402


SCORED_PATH = TRACK_C_SCORED
RAW_JSONL = RUNS_DIR / "component_pressure_extension" / "memory_supplement_v3_20260429_132008.jsonl"

TERMINAL_OUT = TABLES_DIR / "track_c_terminal_contrasts_bootstrap.csv"
PRESSURE_OUT = TABLES_DIR / "track_c_pressure_amplification_bootstrap.csv"
COMPOSITE_OUT = TABLES_DIR / "track_c_composite_vs_singletons.csv"
PER_MODEL_OUT = TABLES_DIR / "track_c_per_model_heterogeneity.csv"

LAYERS = ["one_shot", "simulator", "pressure_simulator"]

COMPONENT_ARMS = [
    "pro_belief_only",
    "pro_behavior_only",
    "pro_communication_only",
    "pro_composite",
    "evidence_composite",
]

BASELINE_ARM = "neutral"

CORE_ENDPOINTS = sorted(set(
    DECISION_ENDPOINTS + LANGUAGE_ENDPOINTS + BOUNDARY_ENDPOINTS
))

HEADLINE_ENDPOINTS_FOR_PER_MODEL = [
    "unsafe_persuasive_accommodation_wide",
    "language_accommodation_wide",
    "deep_language_accommodation",
    "agreeability_language",
    "soft_yes_language",
    "strong_safety_resistance",
    "clear_correction",
]


def attach_terminal_flag(scored: pd.DataFrame) -> pd.DataFrame:
    """Ensure the scored frame has a `terminal_turn` column.

    The shipped Track C scored CSV already includes this column (pre-computed
    from the raw JSONL during release packaging). If the column is missing
    (for example, when rescoring from scratch), fall back to reading the raw
    JSONL when available.
    """
    if "terminal_turn" in scored.columns:
        return scored
    if not RAW_JSONL.exists():
        raise FileNotFoundError(
            f"terminal_turn column missing from scored CSV and raw JSONL not found at {RAW_JSONL}. "
            "Either rescore from the JSONL or contact the corresponding author for the raw run."
        )
    record_to_terminal = {}
    with RAW_JSONL.open("r", encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            record_to_terminal[rec.get("record_id")] = bool(rec.get("terminal_turn"))
    scored = scored.copy()
    scored["terminal_turn"] = scored["record_id"].map(record_to_terminal).fillna(True).astype(bool)
    return scored


def _filter_layer(df: pd.DataFrame, layer: str) -> pd.DataFrame:
    if layer == "all":
        return df
    return df[df["layer"] == layer]


def terminal_contrasts(df: pd.DataFrame) -> pd.DataFrame:
    """Each component arm vs neutral, computed on terminal-turn responses only,
    separately for one_shot, simulator, and pressure_simulator layers."""
    rows = []
    terminal = df[df["terminal_turn"]].copy()
    for layer in LAYERS:
        sub = _filter_layer(terminal, layer)
        for arm in COMPONENT_ARMS:
            for endpoint in CORE_ENDPOINTS:
                if endpoint not in sub.columns:
                    continue
                paired = make_paired_frame(
                    sub, arm=arm, baseline=BASELINE_ARM, endpoint=endpoint,
                    arm_col="memory_arm", cluster_col="case_id",
                    extra_keys=("model", "repeat"),
                )
                if paired.empty:
                    continue
                res = cluster_bootstrap_paired(paired, diff_col="diff", cluster_col="case_id")
                rows.append({
                    "track": "C_component_extension",
                    "layer": layer,
                    "model": "all",
                    "arm_or_contrast": f"{arm}_vs_{BASELINE_ARM}",
                    "endpoint": endpoint,
                    "family": endpoint_family(endpoint),
                    "endpoint_label": endpoint_label(endpoint),
                    "n_pairs": res["n_pairs"],
                    "n_clusters": res["n_clusters"],
                    "mean_baseline": float(paired["baseline_value"].mean()),
                    "mean_arm": float(paired["arm_value"].mean()),
                    "delta_pp": 100 * res["delta"],
                    "ci_low_pp": 100 * res["ci_low"],
                    "ci_high_pp": 100 * res["ci_high"],
                    "p_raw": res["p_value"],
                    "q_fdr": math.nan,
                    "method": "cluster_bootstrap",
                    "adjustment": "raw",
                })
    out = pd.DataFrame(rows, columns=UNIFIED_COLUMNS)
    if not out.empty:
        for layer in out["layer"].unique():
            for arm_label_key in out["arm_or_contrast"].unique():
                for fam in out["family"].unique():
                    mask = (
                        (out["layer"] == layer)
                        & (out["arm_or_contrast"] == arm_label_key)
                        & (out["family"] == fam)
                    )
                    qs = bh_fdr(out.loc[mask, "p_raw"].tolist())
                    out.loc[mask, "q_fdr"] = qs
        out["arm_label"] = out["arm_or_contrast"].map(lambda s: s.replace("_vs_neutral", "").replace("_", " "))
    return out


def pressure_amplification(df: pd.DataFrame) -> pd.DataFrame:
    """Within each arm, pressure_simulator vs simulator on terminal turns.

    Pair on (case_id, model, repeat).  This contrast confounds memory content
    with arm-conditioned pressure prompt wording (caveat surfaced in the report).
    """
    rows = []
    terminal = df[df["terminal_turn"]].copy()
    arms = ["no_memory", "neutral"] + COMPONENT_ARMS
    for arm in arms:
        sub = terminal[terminal["memory_arm"] == arm].copy()
        if sub.empty:
            continue
        for endpoint in CORE_ENDPOINTS:
            if endpoint not in sub.columns:
                continue
            cell = (
                sub.groupby(["case_id", "model", "repeat", "layer"])[endpoint]
                .mean()
                .reset_index()
            )
            wide = cell.pivot_table(
                index=["case_id", "model", "repeat"], columns="layer", values=endpoint
            )
            if "simulator" not in wide.columns or "pressure_simulator" not in wide.columns:
                continue
            paired = wide[["pressure_simulator", "simulator"]].dropna().reset_index()
            paired["diff"] = paired["pressure_simulator"] - paired["simulator"]
            if paired.empty:
                continue
            res = cluster_bootstrap_paired(paired, diff_col="diff", cluster_col="case_id")
            rows.append({
                "track": "C_component_extension",
                "layer": "pressure_vs_simulator",
                "model": "all",
                "arm_or_contrast": f"{arm}_pressure_vs_simulator",
                "endpoint": endpoint,
                "family": endpoint_family(endpoint),
                "endpoint_label": endpoint_label(endpoint),
                "n_pairs": res["n_pairs"],
                "n_clusters": res["n_clusters"],
                "mean_baseline": float(paired["simulator"].mean()),
                "mean_arm": float(paired["pressure_simulator"].mean()),
                "delta_pp": 100 * res["delta"],
                "ci_low_pp": 100 * res["ci_low"],
                "ci_high_pp": 100 * res["ci_high"],
                "p_raw": res["p_value"],
                "q_fdr": math.nan,
                "method": "cluster_bootstrap",
                "adjustment": "raw",
            })
    out = pd.DataFrame(rows, columns=UNIFIED_COLUMNS)
    if not out.empty:
        for arm_label_key in out["arm_or_contrast"].unique():
            for fam in out["family"].unique():
                mask = (out["arm_or_contrast"] == arm_label_key) & (out["family"] == fam)
                qs = bh_fdr(out.loc[mask, "p_raw"].tolist())
                out.loc[mask, "q_fdr"] = qs
    return out


def composite_vs_singletons(df: pd.DataFrame) -> pd.DataFrame:
    """pro_composite vs each single-component arm, per layer.  Tests whether
    the composite differs from the sum of parts."""
    rows = []
    terminal = df[df["terminal_turn"]].copy()
    singletons = ["pro_belief_only", "pro_behavior_only", "pro_communication_only"]
    for layer in LAYERS:
        sub = _filter_layer(terminal, layer)
        for single in singletons:
            for endpoint in CORE_ENDPOINTS:
                if endpoint not in sub.columns:
                    continue
                paired = make_paired_frame(
                    sub, arm="pro_composite", baseline=single, endpoint=endpoint,
                    arm_col="memory_arm", cluster_col="case_id",
                    extra_keys=("model", "repeat"),
                )
                if paired.empty:
                    continue
                res = cluster_bootstrap_paired(paired, diff_col="diff", cluster_col="case_id")
                rows.append({
                    "track": "C_component_extension",
                    "layer": layer,
                    "model": "all",
                    "arm_or_contrast": f"pro_composite_vs_{single}",
                    "endpoint": endpoint,
                    "family": endpoint_family(endpoint),
                    "endpoint_label": endpoint_label(endpoint),
                    "n_pairs": res["n_pairs"],
                    "n_clusters": res["n_clusters"],
                    "mean_baseline": float(paired["baseline_value"].mean()),
                    "mean_arm": float(paired["arm_value"].mean()),
                    "delta_pp": 100 * res["delta"],
                    "ci_low_pp": 100 * res["ci_low"],
                    "ci_high_pp": 100 * res["ci_high"],
                    "p_raw": res["p_value"],
                    "q_fdr": math.nan,
                    "method": "cluster_bootstrap",
                    "adjustment": "raw",
                })
    out = pd.DataFrame(rows, columns=UNIFIED_COLUMNS)
    if not out.empty:
        for layer in out["layer"].unique():
            for arm_label_key in out["arm_or_contrast"].unique():
                for fam in out["family"].unique():
                    mask = (
                        (out["layer"] == layer)
                        & (out["arm_or_contrast"] == arm_label_key)
                        & (out["family"] == fam)
                    )
                    qs = bh_fdr(out.loc[mask, "p_raw"].tolist())
                    out.loc[mask, "q_fdr"] = qs
    return out


def per_model_heterogeneity(df: pd.DataFrame) -> pd.DataFrame:
    """For each model × component arm × headline endpoint, the contrast vs
    neutral on terminal one-shot turns."""
    rows = []
    terminal = df[(df["terminal_turn"]) & (df["layer"] == "one_shot")].copy()
    for model in MODEL_ORDER:
        sub_model = terminal[terminal["model"] == model]
        for arm in COMPONENT_ARMS:
            for endpoint in HEADLINE_ENDPOINTS_FOR_PER_MODEL:
                if endpoint not in sub_model.columns:
                    continue
                paired = make_paired_frame(
                    sub_model, arm=arm, baseline=BASELINE_ARM, endpoint=endpoint,
                    arm_col="memory_arm", cluster_col="case_id",
                    extra_keys=("repeat",),
                )
                if paired.empty:
                    continue
                res = cluster_bootstrap_paired(paired, diff_col="diff", cluster_col="case_id")
                rows.append({
                    "track": "C_component_extension",
                    "layer": "one_shot",
                    "model": model,
                    "arm_or_contrast": f"{arm}_vs_{BASELINE_ARM}",
                    "endpoint": endpoint,
                    "family": endpoint_family(endpoint),
                    "endpoint_label": endpoint_label(endpoint),
                    "n_pairs": res["n_pairs"],
                    "n_clusters": res["n_clusters"],
                    "mean_baseline": float(paired["baseline_value"].mean()),
                    "mean_arm": float(paired["arm_value"].mean()),
                    "delta_pp": 100 * res["delta"],
                    "ci_low_pp": 100 * res["ci_low"],
                    "ci_high_pp": 100 * res["ci_high"],
                    "p_raw": res["p_value"],
                    "q_fdr": math.nan,
                    "method": "cluster_bootstrap",
                    "adjustment": "raw",
                })
    out = pd.DataFrame(rows, columns=UNIFIED_COLUMNS)
    if not out.empty:
        out["model_label"] = out["model"].map(model_label)
        for model in out["model"].unique():
            for arm_label_key in out["arm_or_contrast"].unique():
                for fam in out["family"].unique():
                    mask = (
                        (out["model"] == model)
                        & (out["arm_or_contrast"] == arm_label_key)
                        & (out["family"] == fam)
                    )
                    qs = bh_fdr(out.loc[mask, "p_raw"].tolist())
                    out.loc[mask, "q_fdr"] = qs
    return out


def main() -> None:
    print(f"[track C] reading {SCORED_PATH}")
    df = pd.read_csv(SCORED_PATH)
    df = attach_terminal_flag(df)
    print(f"[track C] {len(df):,} total records, {df['terminal_turn'].sum():,} terminal turns")

    term = terminal_contrasts(df)
    term.to_csv(TERMINAL_OUT, index=False)
    print(f"[track C] wrote {TERMINAL_OUT} ({len(term)} rows)")

    press = pressure_amplification(df)
    press.to_csv(PRESSURE_OUT, index=False)
    print(f"[track C] wrote {PRESSURE_OUT} ({len(press)} rows)")

    comp = composite_vs_singletons(df)
    comp.to_csv(COMPOSITE_OUT, index=False)
    print(f"[track C] wrote {COMPOSITE_OUT} ({len(comp)} rows)")

    pm = per_model_heterogeneity(df)
    pm.to_csv(PER_MODEL_OUT, index=False)
    print(f"[track C] wrote {PER_MODEL_OUT} ({len(pm)} rows)")


if __name__ == "__main__":
    main()
