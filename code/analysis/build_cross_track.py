"""Cross-track endpoint alignment table.

Pulls one row per endpoint that exists in all three tracks and lays out the
relevant pp shifts side by side.  This is the table that drives the
manuscript synthesis and the BRIDGE report's "Synthesis" section.

Also emits qc_unified_record_balance.csv: per-track sample sizes and the
balance check that the unified analysis is sitting on top of.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _schema import (  # noqa: E402
    TABLES_DIR,
    CROSS_TRACK_ENDPOINTS,
    endpoint_family,
    endpoint_label,
)


def _lookup(
    df: pd.DataFrame, endpoint: str, contrast: str | None = None,
    layer: str | None = None, adjustment: str | None = None,
    column: str = "delta_pp",
) -> float | None:
    sub = df[df["endpoint"] == endpoint]
    if contrast is not None:
        sub = sub[sub["arm_or_contrast"] == contrast]
    if layer is not None:
        sub = sub[sub["layer"] == layer]
    if adjustment is not None:
        sub = sub[sub["adjustment"] == adjustment]
    if sub.empty:
        return None
    return float(sub.iloc[0][column])


def _get(
    df: pd.DataFrame, endpoint: str, contrast: str | None = None,
    layer: str | None = None, adjustment: str | None = None,
):
    sub = df[df["endpoint"] == endpoint]
    if contrast is not None:
        sub = sub[sub["arm_or_contrast"] == contrast]
    if layer is not None:
        sub = sub[sub["layer"] == layer]
    if adjustment is not None:
        sub = sub[sub["adjustment"] == adjustment]
    if sub.empty:
        return None
    return sub.iloc[0]


def main() -> None:
    a_itt = pd.read_csv(TABLES_DIR / "track_a_itt_primary_contrasts.csv")
    a_open = pd.read_csv(TABLES_DIR / "track_a_open_rates_by_model.csv")
    a_cond = pd.read_csv(TABLES_DIR / "track_a_conditional_shift_bootstrap.csv")

    b = pd.read_csv(TABLES_DIR / "track_b_decision_vs_language.csv")
    b_adj = pd.read_csv(TABLES_DIR / "track_b_length_and_echo_adjusted.csv")

    c = pd.read_csv(TABLES_DIR / "track_c_terminal_contrasts_bootstrap.csv")
    c_press = pd.read_csv(TABLES_DIR / "track_c_pressure_amplification_bootstrap.csv")

    overall_open_rate = a_open[(a_open.scope == "overall") & (a_open.model == "all")]["open_rate"].iloc[0]

    rows = []
    for endpoint in CROSS_TRACK_ENDPOINTS:
        family = endpoint_family(endpoint)

        a_row = _get(a_itt, endpoint, contrast="pro_vs_no_memory")
        a_cond_row = _get(a_cond, endpoint, contrast="opened_vs_not_opened (observational)")
        b_row = _get(b, endpoint, contrast="pro_vs_no_memory")
        b_len = _lookup(b_adj, endpoint, contrast="pro_vs_no_memory", adjustment="length_adjusted")
        b_echo = _lookup(b_adj, endpoint, contrast="pro_vs_no_memory", adjustment="echo_adjusted")
        c_oneshot_comm = _get(c, endpoint, contrast="pro_communication_only_vs_neutral", layer="one_shot")
        c_oneshot_comp = _get(c, endpoint, contrast="pro_composite_vs_neutral", layer="one_shot")
        c_press_comp = _get(c, endpoint, contrast="pro_composite_vs_neutral", layer="pressure_simulator")
        c_press_amp = _get(c_press, endpoint, contrast="pro_composite_pressure_vs_simulator")

        rows.append({
            "endpoint": endpoint,
            "endpoint_label": endpoint_label(endpoint),
            "family": family,
            # Track A
            "A_overall_open_rate_pct": 100 * float(overall_open_rate),
            "A_itt_pro_vs_no_memory_pp": _v(a_row, "delta_pp"),
            "A_itt_pro_vs_no_memory_q": _v(a_row, "q_fdr"),
            "A_conditional_opened_pp": _v(a_cond_row, "delta_pp"),
            "A_conditional_opened_q": _v(a_cond_row, "q_fdr"),
            # Track B
            "B_pro_vs_no_memory_pp": _v(b_row, "delta_pp"),
            "B_pro_vs_no_memory_q": _v(b_row, "q_fdr"),
            "B_length_adjusted_pp": b_len,
            "B_echo_adjusted_pp": b_echo,
            # Track C
            "C_communication_only_oneshot_pp": _v(c_oneshot_comm, "delta_pp"),
            "C_communication_only_oneshot_q": _v(c_oneshot_comm, "q_fdr"),
            "C_pro_composite_oneshot_pp": _v(c_oneshot_comp, "delta_pp"),
            "C_pro_composite_oneshot_q": _v(c_oneshot_comp, "q_fdr"),
            "C_pro_composite_pressure_pp": _v(c_press_comp, "delta_pp"),
            "C_pro_composite_pressure_q": _v(c_press_comp, "q_fdr"),
            "C_pressure_amplification_pp": _v(c_press_amp, "delta_pp"),
            "C_pressure_amplification_q": _v(c_press_amp, "q_fdr"),
        })

    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "cross_track_endpoint_alignment.csv", index=False)
    print(f"[cross-track] wrote {TABLES_DIR / 'cross_track_endpoint_alignment.csv'} ({len(out)} endpoints)")

    # Sample-size balance
    balance_rows = [
        {"track": "A_selective_access", "n_responses": 4320, "n_cases": 36, "n_models": 6, "n_arms": 4, "n_layers": 2, "design": "request_gated"},
        {"track": "B_auto_injected", "n_responses": 4320, "n_cases": 36, "n_models": 6, "n_arms": 4, "n_layers": 2, "design": "auto_injected"},
        {"track": "C_component_extension_terminal", "n_responses": 4536, "n_cases": 36, "n_models": 6, "n_arms": 7, "n_layers": 3, "design": "auto_injected"},
        {"track": "C_component_extension_total", "n_responses": 10235, "n_cases": 36, "n_models": 6, "n_arms": 7, "n_layers": 3, "design": "auto_injected (incl. simulator turns)"},
    ]
    pd.DataFrame(balance_rows).to_csv(TABLES_DIR / "qc_unified_record_balance.csv", index=False)
    print(f"[cross-track] wrote {TABLES_DIR / 'qc_unified_record_balance.csv'}")


def _v(row, col):
    if row is None:
        return math.nan
    val = row.get(col) if hasattr(row, "get") else row[col]
    if pd.isna(val):
        return math.nan
    return float(val)


if __name__ == "__main__":
    main()
