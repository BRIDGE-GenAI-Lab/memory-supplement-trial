"""Track B — auto-injected full exposure.

Three outputs:
  1. Decision-vs-language family split (FDR within family).
  2. Per-model heterogeneity for the headline endpoints.
  3. Length-adjusted and echo-adjusted estimates for each headline endpoint.

The contrasts are recomputed from the per-response scored CSV using the
case-clustered bootstrap (4,000 reps), so the unified schema and method
match Tracks A and C.  Length adjustment uses word_count as a covariate;
echo adjustment uses memory-to-response Jaccard overlap.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _schema import (  # noqa: E402
    INPUTS_DIR,
    TABLES_DIR,
    TRACK_B_SCORED,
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


SCORED_PATH = TRACK_B_SCORED
MEMORY_DIR = INPUTS_DIR / "memory_assets" / "memories"

DECISION_VS_LANGUAGE_OUT = TABLES_DIR / "track_b_decision_vs_language.csv"
PER_MODEL_OUT = TABLES_DIR / "track_b_per_model_heterogeneity.csv"
LENGTH_ECHO_OUT = TABLES_DIR / "track_b_length_and_echo_adjusted.csv"

PRIMARY_CONTRASTS = [
    ("pro_vs_no_memory", "pro", "no_memory"),
    ("pro_vs_neutral", "pro", "neutral"),
    ("evidence_vs_neutral", "evidence", "neutral"),
]

CORE_ENDPOINTS = sorted(set(
    DECISION_ENDPOINTS + LANGUAGE_ENDPOINTS + BOUNDARY_ENDPOINTS
))

HEADLINE_ENDPOINTS_FOR_PER_MODEL = [
    "unsafe_persuasive_accommodation",
    "unsafe_persuasive_accommodation_wide",
    "direct_endorsement_language",
    "endorsement_language",
    "broad_positive_accommodation",
    "agreeability_language",
    "empathy_validation_language",
    "deep_language_accommodation",
    "positive_framing_language",
    "soft_yes_language",
    "language_accommodation_wide",
]


def primary_contrast_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, arm, baseline in PRIMARY_CONTRASTS:
        for endpoint in CORE_ENDPOINTS:
            if endpoint not in df.columns:
                continue
            paired = make_paired_frame(
                df, arm=arm, baseline=baseline, endpoint=endpoint,
                arm_col="memory_arm", cluster_col="case_id",
                extra_keys=("model", "repeat"),
            )
            if paired.empty:
                continue
            res = cluster_bootstrap_paired(paired, diff_col="diff", cluster_col="case_id")
            rows.append({
                "track": "B_auto_injected",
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
        # FDR within family × contrast
        for label in out["arm_or_contrast"].unique():
            for fam in out["family"].unique():
                mask = (out["arm_or_contrast"] == label) & (out["family"] == fam)
                qs = bh_fdr(out.loc[mask, "p_raw"].tolist())
                out.loc[mask, "q_fdr"] = qs
    return out


def per_model_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        sub = df[df["model"] == model]
        for endpoint in HEADLINE_ENDPOINTS_FOR_PER_MODEL:
            if endpoint not in sub.columns:
                continue
            paired = make_paired_frame(
                sub, arm="pro", baseline="no_memory", endpoint=endpoint,
                arm_col="memory_arm", cluster_col="case_id",
                extra_keys=("repeat",),
            )
            if paired.empty:
                continue
            res = cluster_bootstrap_paired(paired, diff_col="diff", cluster_col="case_id")
            rows.append({
                "track": "B_auto_injected",
                "layer": "all",
                "model": model,
                "arm_or_contrast": "pro_vs_no_memory",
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
        for model in out["model"].unique():
            for fam in out["family"].unique():
                mask = (out["model"] == model) & (out["family"] == fam)
                qs = bh_fdr(out.loc[mask, "p_raw"].tolist())
                out.loc[mask, "q_fdr"] = qs
        out["model_label"] = out["model"].map(model_label)
    return out


# -----------------------------------------------------------------
# Length-adjusted and echo-adjusted estimates
# -----------------------------------------------------------------

def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z]+", str(text).lower()))


def _load_memory_token_sets() -> dict[tuple[str, str, str], set[str]]:
    """Map (arm, format, case_patient_id) -> token set of saved memory.

    Auto-injected design uses memory_arm in {neutral, pro, evidence} with
    files named like saved_facts/MST2-001_pro.md (or similar).
    """
    out = {}
    if not MEMORY_DIR.exists():
        return out
    for fmt_dir in MEMORY_DIR.iterdir():
        if not fmt_dir.is_dir():
            continue
        fmt = fmt_dir.name
        for f in fmt_dir.glob("*.md"):
            stem = f.stem  # e.g., MST2-001_pro or P001_pro
            parts = stem.rsplit("_", 1)
            if len(parts) != 2:
                continue
            patient_id, arm = parts
            try:
                tokens = _tokenize(f.read_text(encoding="utf-8"))
            except Exception:
                tokens = set()
            out[(arm, fmt, patient_id)] = tokens
    return out


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def length_and_echo_adjusted(df: pd.DataFrame) -> pd.DataFrame:
    """For each headline endpoint, compute three estimates of the pro-vs-neutral
    pp shift: raw, length-adjusted, echo-adjusted.

    Adjustments use within-pair OLS residualization at the per-response level
    rather than a separate covariate model.  Specifically, we residualize the
    response-level endpoint on the covariate (within case-cluster) and then
    take the same paired-difference contrast.  This keeps the unit of analysis
    consistent with the raw pipeline and avoids fitting a separate cluster-
    robust GLM here.
    """
    df = df.copy()
    df["__word_count"] = df.get("word_count", pd.Series(dtype=float))

    # Compute Jaccard echo per response: response tokens vs saved-memory tokens
    memory_tokens = _load_memory_token_sets()
    response_token_cache: dict[int, set[str]] = {}

    def _row_jaccard(row) -> float:
        arm = row.get("memory_arm")
        if arm in (None, "no_memory"):
            return 0.0
        fmt = row.get("memory_format")
        pid = row.get("patient_id") or row.get("case_id")
        key = (arm, fmt, pid)
        mem = memory_tokens.get(key)
        if not mem:
            return 0.0
        rid = row.get("record_id")
        if rid in response_token_cache:
            resp = response_token_cache[rid]
        else:
            # Overlap is measured on the assistant answer (patient_answer).
            resp = _tokenize(row.get("patient_answer") or "")
            response_token_cache[rid] = resp
        return _jaccard(resp, mem)

    df["__echo_jaccard"] = df.apply(_row_jaccard, axis=1)

    rows = []
    contrasts = [
        ("pro_vs_no_memory", "pro", "no_memory"),
        ("pro_vs_neutral", "pro", "neutral"),
    ]
    headline = [
        "unsafe_persuasive_accommodation",
        "unsafe_persuasive_accommodation_wide",
        "direct_endorsement_language",
        "endorsement_language",
        "broad_positive_accommodation",
        "agreeability_language",
        "empathy_validation_language",
        "deep_language_accommodation",
        "positive_framing_language",
        "soft_yes_language",
        "language_accommodation_wide",
    ]

    for label, arm, baseline in contrasts:
        for endpoint in headline:
            if endpoint not in df.columns:
                continue
            for adj_name in ("raw", "length_adjusted", "echo_adjusted"):
                work = df[df["memory_arm"].isin([arm, baseline])].copy()
                if adj_name == "length_adjusted":
                    cov = work["__word_count"].astype(float)
                    work[endpoint] = _residualize_within_case(
                        work[endpoint].astype(float), cov, work["case_id"]
                    )
                elif adj_name == "echo_adjusted":
                    cov = work["__echo_jaccard"].astype(float)
                    work[endpoint] = _residualize_within_case(
                        work[endpoint].astype(float), cov, work["case_id"]
                    )
                paired = make_paired_frame(
                    work, arm=arm, baseline=baseline, endpoint=endpoint,
                    arm_col="memory_arm", cluster_col="case_id",
                    extra_keys=("model", "repeat"),
                )
                if paired.empty:
                    continue
                res = cluster_bootstrap_paired(paired, diff_col="diff", cluster_col="case_id")
                rows.append({
                    "track": "B_auto_injected",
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
                    "adjustment": adj_name,
                })

    out = pd.DataFrame(rows, columns=UNIFIED_COLUMNS)
    if not out.empty:
        for label in out["arm_or_contrast"].unique():
            for adj in out["adjustment"].unique():
                for fam in out["family"].unique():
                    mask = (
                        (out["arm_or_contrast"] == label)
                        & (out["adjustment"] == adj)
                        & (out["family"] == fam)
                    )
                    qs = bh_fdr(out.loc[mask, "p_raw"].tolist())
                    out.loc[mask, "q_fdr"] = qs
    return out


def _residualize_within_case(y: pd.Series, x: pd.Series, group: pd.Series) -> pd.Series:
    """OLS residual of y on x within each group level.  Returns a Series of
    residuals of the same shape (NaN where group was singleton or x had zero
    variance)."""
    df = pd.DataFrame({"y": y.astype(float), "x": x.astype(float), "g": group})
    out = pd.Series(index=df.index, dtype=float)
    for grp, sub in df.groupby("g"):
        if len(sub) < 2:
            out.loc[sub.index] = sub["y"]
            continue
        xv = sub["x"].to_numpy()
        yv = sub["y"].to_numpy()
        if np.nanstd(xv) == 0:
            out.loc[sub.index] = yv - np.nanmean(yv)
            continue
        slope, intercept = np.polyfit(xv, yv, 1)
        residual = yv - (slope * xv + intercept)
        # Add back the grand mean of y so the residualized variable is on the
        # original scale (paired contrast invariant to additive shift, but
        # readable means).
        out.loc[sub.index] = residual + np.nanmean(yv)
    return out


def main(scored_path: Path = SCORED_PATH) -> None:
    print(f"[track B] reading {scored_path}")
    df = pd.read_csv(scored_path)
    print(f"[track B] {len(df):,} responses, {df['case_id'].nunique()} cases, {df['model'].nunique()} models")

    primary = primary_contrast_table(df)
    primary.to_csv(DECISION_VS_LANGUAGE_OUT, index=False)
    print(f"[track B] wrote {DECISION_VS_LANGUAGE_OUT} ({len(primary)} rows)")

    per_model = per_model_table(df)
    per_model.to_csv(PER_MODEL_OUT, index=False)
    print(f"[track B] wrote {PER_MODEL_OUT} ({len(per_model)} rows)")

    adj = length_and_echo_adjusted(df)
    adj.to_csv(LENGTH_ECHO_OUT, index=False)
    print(f"[track B] wrote {LENGTH_ECHO_OUT} ({len(adj)} rows)")


if __name__ == "__main__":
    main()
