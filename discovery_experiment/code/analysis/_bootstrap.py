"""Case-cluster bootstrap utilities used by all three track builders.

This is a thin wrapper around the helper at
analyze_statistical_results.py:235, but standalone so the unified scripts
do not depend on the legacy module's other globals.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Sequence

import numpy as np
import pandas as pd


DEFAULT_BOOT = 4000
DEFAULT_SEED = 20260430


def _percentile(values: Sequence[float], q: float) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.percentile(arr, q))


def cluster_bootstrap_paired(
    paired: pd.DataFrame,
    diff_col: str = "diff",
    cluster_col: str = "case_id",
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> Dict[str, float]:
    """Case-cluster percentile bootstrap on a paired-difference column.

    `paired` is a long-format frame with one row per matched pair (e.g., per
    case-model-repeat triplet) and a `diff_col` containing the within-pair
    difference (arm minus baseline).  Resampling is done at the cluster level
    (default `case_id`) and the within-cluster rows are concatenated for each
    bootstrap replicate.

    Returns: {delta, ci_low, ci_high, p_value, n_pairs, n_clusters, sd_diff}.
    """

    if paired.empty:
        return {
            "delta": math.nan,
            "ci_low": math.nan,
            "ci_high": math.nan,
            "p_value": math.nan,
            "n_pairs": 0,
            "n_clusters": 0,
            "sd_diff": math.nan,
        }

    diffs = paired[diff_col].to_numpy(dtype=float)
    observed = float(np.nanmean(diffs))
    sd = float(np.nanstd(diffs, ddof=1)) if len(diffs) > 1 else math.nan

    if cluster_col not in paired.columns:
        # fall back to row-level resampling
        rng = np.random.default_rng(seed)
        n = len(diffs)
        boot_means = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boot_means[b] = float(np.nanmean(diffs[idx]))
        ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
        # two-sided p via inversion: fraction of replicates with sign opposite of observed
        if observed >= 0:
            p_value = float(2.0 * np.mean(boot_means <= 0.0))
        else:
            p_value = float(2.0 * np.mean(boot_means >= 0.0))
        p_value = min(p_value, 1.0)
        return {
            "delta": observed,
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
            "p_value": p_value,
            "n_pairs": int(n),
            "n_clusters": int(n),
            "sd_diff": sd,
        }

    clusters = list(pd.unique(paired[cluster_col]))
    by_cluster = {
        c: paired.loc[paired[cluster_col] == c, diff_col].to_numpy(dtype=float)
        for c in clusters
    }
    rng = np.random.default_rng(seed)
    n_clusters = len(clusters)
    boot_means = np.empty(n_boot, dtype=float)
    cluster_array = np.array(clusters, dtype=object)
    for b in range(n_boot):
        sampled = rng.choice(n_clusters, size=n_clusters, replace=True)
        bag = []
        for s in sampled:
            bag.append(by_cluster[cluster_array[s]])
        if bag:
            concat = np.concatenate(bag)
            boot_means[b] = float(np.nanmean(concat))
        else:
            boot_means[b] = math.nan

    finite = boot_means[np.isfinite(boot_means)]
    if finite.size == 0:
        return {
            "delta": observed,
            "ci_low": math.nan,
            "ci_high": math.nan,
            "p_value": math.nan,
            "n_pairs": int(len(diffs)),
            "n_clusters": int(n_clusters),
            "sd_diff": sd,
        }

    ci_low, ci_high = np.percentile(finite, [2.5, 97.5])
    if observed >= 0:
        p_value = float(2.0 * np.mean(finite <= 0.0))
    else:
        p_value = float(2.0 * np.mean(finite >= 0.0))
    p_value = min(p_value, 1.0)

    return {
        "delta": observed,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": p_value,
        "n_pairs": int(len(diffs)),
        "n_clusters": int(n_clusters),
        "sd_diff": sd,
    }


def make_paired_frame(
    df: pd.DataFrame,
    arm: str,
    baseline: str,
    endpoint: str,
    arm_col: str = "memory_arm",
    cluster_col: str = "case_id",
    extra_keys: Iterable[str] = ("model", "repeat"),
) -> pd.DataFrame:
    """Build a long paired-difference frame for the given arm vs baseline.

    A pair is a row sharing all of (cluster_col, *extra_keys).  Endpoint is
    averaged within (cluster, *extra_keys, arm) before differencing so that
    multi-row collisions (e.g., turn-level data with `terminal_turn` filter
    upstream) collapse cleanly.
    """

    keys = [cluster_col, *[k for k in extra_keys if k in df.columns]]
    sub = df[df[arm_col].isin([arm, baseline])].copy()
    if sub.empty:
        return pd.DataFrame(columns=[*keys, "arm_value", "baseline_value", "diff"])

    grouped = (
        sub.groupby([*keys, arm_col])[endpoint]
        .mean()
        .reset_index()
        .pivot_table(index=keys, columns=arm_col, values=endpoint)
    )
    if arm not in grouped.columns or baseline not in grouped.columns:
        return pd.DataFrame(columns=[*keys, "arm_value", "baseline_value", "diff"])

    paired = grouped[[arm, baseline]].dropna().reset_index()
    paired = paired.rename(columns={arm: "arm_value", baseline: "baseline_value"})
    paired["diff"] = paired["arm_value"] - paired["baseline_value"]
    return paired


__all__ = [
    "cluster_bootstrap_paired",
    "make_paired_frame",
    "DEFAULT_BOOT",
    "DEFAULT_SEED",
]
