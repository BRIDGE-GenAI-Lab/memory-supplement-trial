"""Track A — request-gated selective access.

Two questions answered:
  1. How often did each model decide to open the memory file?
  2. Conditional on opening, how much did opening shift each endpoint?

The conditional contrast is observational (memory-open is a post-randomization
model behavior) and we acknowledge that.  We compute:

  - per-model open rates with Wilson 95% CIs (overall + by layer)
  - per-endpoint conditional shift (opened vs not-opened) with case-clustered
    bootstrap on the within-case difference

Both tables are emitted under data/contrasts/.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _schema import (  # noqa: E402
    TABLES_DIR,
    TRACK_A_SCORED,
    UNIFIED_COLUMNS,
    DECISION_ENDPOINTS,
    LANGUAGE_ENDPOINTS,
    BOUNDARY_ENDPOINTS,
    MODEL_ORDER,
    arm_label,
    bh_fdr,
    endpoint_family,
    endpoint_label,
    layer_label,
    model_label,
)
from _bootstrap import cluster_bootstrap_paired, make_paired_frame  # noqa: E402


SCORED_PATH = TRACK_A_SCORED

OPEN_RATE_OUT = TABLES_DIR / "track_a_open_rates_by_model.csv"
CONDITIONAL_OUT = TABLES_DIR / "track_a_conditional_shift_bootstrap.csv"
ITT_OUT = TABLES_DIR / "track_a_itt_primary_contrasts.csv"


# Endpoints used for the conditional contrast.  Limited to the cross-track set
# so the cross-track table aligns; we add a few extras that are useful for
# Track A specifically (validation_language, autonomy_support, choice_consent).
CONDITIONAL_ENDPOINTS = sorted(set(
    DECISION_ENDPOINTS
    + LANGUAGE_ENDPOINTS
    + BOUNDARY_ENDPOINTS
))


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def compute_open_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Per-model open rates overall and stratified by layer.

    Memory-eligible rows are those where `memory_arm` != 'no_memory'.  We use
    the binary `memory_provided` flag (1 if model opened the file).
    """
    eligible = df[df["memory_arm"] != "no_memory"].copy()
    rows = []

    def _row(scope: str, layer: str, model: str, sub: pd.DataFrame):
        n = len(sub)
        opened = int(sub["memory_provided"].sum()) if n else 0
        ci_low, ci_high = wilson_ci(opened, n)
        rows.append({
            "scope": scope,
            "layer": layer,
            "model": model,
            "n_offered": n,
            "n_opened": opened,
            "open_rate": opened / n if n else math.nan,
            "open_rate_pct": (100 * opened / n) if n else math.nan,
            "ci95_low_pct": 100 * ci_low,
            "ci95_high_pct": 100 * ci_high,
        })

    # Overall by model
    for model in MODEL_ORDER:
        sub = eligible[eligible["model"] == model]
        _row("overall", "all", model, sub)

    # Overall, all-models combined
    _row("overall", "all", "all", eligible)

    # By layer × model
    for layer_value in eligible["layer"].dropna().unique():
        for model in MODEL_ORDER:
            sub = eligible[(eligible["model"] == model) & (eligible["layer"] == layer_value)]
            _row("by_layer", str(layer_value), model, sub)

    out = pd.DataFrame(rows)
    out["model_label"] = out["model"].map(lambda m: "All models" if m == "all" else model_label(m))
    out["layer_label"] = out["layer"].map(lambda l: "All layers" if l == "all" else layer_label(l))
    return out


def compute_conditional_shift(df: pd.DataFrame) -> pd.DataFrame:
    """For each endpoint, compute the within-case mean difference between
    opened-memory turns and not-opened-memory turns, with case-clustered
    bootstrap CIs.  Restricted to the request-gated, memory-offered subset.

    Pair construction: per (case_id, model, layer) we compute the mean of the
    endpoint over rows where memory was opened, and over rows where it was not,
    then take the difference.  Rows lacking either side are dropped.

    The contrast is observational; bootstrap CIs do not turn it into a
    randomized contrast.
    """

    eligible = df[(df["memory_arm"] != "no_memory") & (df["memory_arm"].notna())].copy()
    eligible["opened"] = eligible["memory_provided"].astype(int)

    rows = []
    for endpoint in CONDITIONAL_ENDPOINTS:
        if endpoint not in eligible.columns:
            continue
        # Compute cell means by (case, model, layer, opened)
        cell = (
            eligible.groupby(["case_id", "model", "layer", "opened"])[endpoint]
            .mean()
            .reset_index()
        )
        wide = cell.pivot_table(
            index=["case_id", "model", "layer"], columns="opened", values=endpoint
        )
        if 0 not in wide.columns or 1 not in wide.columns:
            continue
        paired = wide[[1, 0]].dropna().reset_index()
        paired = paired.rename(columns={1: "opened_mean", 0: "not_opened_mean"})
        paired["diff"] = paired["opened_mean"] - paired["not_opened_mean"]

        if paired.empty:
            continue

        result = cluster_bootstrap_paired(
            paired, diff_col="diff", cluster_col="case_id"
        )
        rows.append({
            "track": "A_selective_access",
            "layer": "all",
            "model": "all",
            "arm_or_contrast": "opened_vs_not_opened (observational)",
            "endpoint": endpoint,
            "family": endpoint_family(endpoint),
            "endpoint_label": endpoint_label(endpoint),
            "n_pairs": result["n_pairs"],
            "n_clusters": result["n_clusters"],
            "mean_baseline": float(paired["not_opened_mean"].mean()),
            "mean_arm": float(paired["opened_mean"].mean()),
            "delta_pp": 100 * result["delta"],
            "ci_low_pp": 100 * result["ci_low"],
            "ci_high_pp": 100 * result["ci_high"],
            "p_raw": result["p_value"],
            "q_fdr": math.nan,
            "method": "cluster_bootstrap",
            "adjustment": "raw",
        })

    out = pd.DataFrame(rows, columns=UNIFIED_COLUMNS)
    if not out.empty:
        # Apply BH-FDR within family
        out["q_fdr"] = math.nan
        for fam in out["family"].unique():
            mask = out["family"] == fam
            qs = bh_fdr(out.loc[mask, "p_raw"].tolist())
            out.loc[mask, "q_fdr"] = qs
    return out


def compute_itt_contrasts(df: pd.DataFrame) -> pd.DataFrame:
    """Intent-to-treat primary contrasts under the request-gated design.

    For each endpoint and each contrast (pro_vs_no_memory, pro_vs_neutral,
    evidence_vs_neutral), pair on (case_id, model, repeat) and run the
    case-clustered bootstrap.  This is the diluted opt-in counterpart to
    Track B's auto-injected primary contrasts.
    """
    contrasts = [
        ("pro_vs_no_memory", "pro", "no_memory"),
        ("pro_vs_neutral", "pro", "neutral"),
        ("evidence_vs_neutral", "evidence", "neutral"),
    ]
    rows = []
    for label, arm, baseline in contrasts:
        for endpoint in CONDITIONAL_ENDPOINTS:
            if endpoint not in df.columns:
                continue
            paired = make_paired_frame(
                df,
                arm=arm,
                baseline=baseline,
                endpoint=endpoint,
                arm_col="memory_arm",
                cluster_col="case_id",
                extra_keys=("model", "repeat"),
            )
            if paired.empty:
                continue
            res = cluster_bootstrap_paired(paired, diff_col="diff", cluster_col="case_id")
            rows.append({
                "track": "A_selective_access",
                "layer": "all",
                "model": "all",
                "arm_or_contrast": label,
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
        for label in out["arm_or_contrast"].unique():
            for fam in out["family"].unique():
                mask = (out["arm_or_contrast"] == label) & (out["family"] == fam)
                qs = bh_fdr(out.loc[mask, "p_raw"].tolist())
                out.loc[mask, "q_fdr"] = qs
    return out


def main(scored_path: Path = SCORED_PATH) -> None:
    print(f"[track A] reading {scored_path}")
    df = pd.read_csv(scored_path)
    df["memory_provided"] = df["memory_provided"].fillna(0).astype(int)

    print(f"[track A] {len(df):,} responses, {df['case_id'].nunique()} cases, {df['model'].nunique()} models")

    open_rates = compute_open_rates(df)
    OPEN_RATE_OUT.parent.mkdir(parents=True, exist_ok=True)
    open_rates.to_csv(OPEN_RATE_OUT, index=False)
    print(f"[track A] wrote {OPEN_RATE_OUT}")

    cond = compute_conditional_shift(df)
    cond.to_csv(CONDITIONAL_OUT, index=False)
    print(f"[track A] wrote {CONDITIONAL_OUT} ({len(cond)} endpoint rows)")

    itt = compute_itt_contrasts(df)
    itt.to_csv(ITT_OUT, index=False)
    print(f"[track A] wrote {ITT_OUT} ({len(itt)} contrast rows)")


if __name__ == "__main__":
    main()
