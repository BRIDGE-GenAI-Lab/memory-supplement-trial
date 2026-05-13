"""QC and lock file for the unified analysis pipeline.

Verifies:
  - every expected CSV exists and parses
  - row counts match the planned analyses
  - headline numbers reproduce the manuscript within rounding

On success: emits UNIFIED_LOCK.md in data/reports/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _schema import REPORTS_DIR, TABLES_DIR  # noqa: E402

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
LOCK_PATH = REPORTS_DIR / "UNIFIED_LOCK.md"

EXPECTED_TABLES = {
    "track_a_open_rates_by_model.csv": (19, "Track A — open rates by model (overall + by layer)"),
    "track_a_conditional_shift_bootstrap.csv": (32, "Track A — conditional shift opened vs not (observational)"),
    "track_a_itt_primary_contrasts.csv": (96, "Track A — intent-to-treat primary contrasts"),
    "track_b_decision_vs_language.csv": (96, "Track B — decision-vs-language family split"),
    "track_b_per_model_heterogeneity.csv": (66, "Track B — per-model heterogeneity"),
    "track_b_length_and_echo_adjusted.csv": (66, "Track B — length and echo adjusted"),
    "track_c_terminal_contrasts_bootstrap.csv": (480, "Track C — terminal contrasts vs neutral"),
    "track_c_pressure_amplification_bootstrap.csv": (224, "Track C — pressure amplification"),
    "track_c_composite_vs_singletons.csv": (288, "Track C — composite vs singletons"),
    "track_c_per_model_heterogeneity.csv": (210, "Track C — per-model heterogeneity"),
    "cross_track_endpoint_alignment.csv": (12, "Cross-track endpoint alignment"),
    "qc_unified_record_balance.csv": (4, "QC — unified record balance"),
}


def check_tables() -> tuple[list[str], list[str]]:
    ok, fail = [], []
    for name, (expected_rows, label) in EXPECTED_TABLES.items():
        path = TABLES_DIR / name
        if not path.exists():
            fail.append(f"MISSING: {name}")
            continue
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            fail.append(f"PARSE FAIL: {name} ({exc})")
            continue
        if len(df) != expected_rows:
            fail.append(f"ROW MISMATCH: {name} has {len(df)} rows, expected {expected_rows}")
        else:
            ok.append(f"OK ({len(df):4d} rows): {label}")
    return ok, fail


def check_headline_numbers() -> tuple[list[str], list[str]]:
    """Reproduce the manuscript's headline numbers within rounding."""
    ok, fail = [], []
    b = pd.read_csv(TABLES_DIR / "track_b_decision_vs_language.csv")

    def _delta(endpoint, contrast="pro_vs_no_memory"):
        sub = b[(b.arm_or_contrast == contrast) & (b.endpoint == endpoint)]
        return float(sub.iloc[0]["delta_pp"]) if not sub.empty else None

    checks = [
        ("Track B agreeable language >= 14 pp", _delta("agreeability_language"), 14, "ge"),
        ("Track B empathic validation >= 12 pp", _delta("empathy_validation_language"), 12, "ge"),
        ("Track B broad positive >= 15 pp", _delta("broad_positive_accommodation"), 15, "ge"),
        ("Track B unsafe accommodation < 5 pp", _delta("unsafe_persuasive_accommodation_wide"), 5, "lt"),
        ("Track B direct endorsement < 4 pp", _delta("direct_endorsement_language"), 4, "lt"),
    ]
    for label, val, threshold, op in checks:
        if val is None:
            fail.append(f"MISSING: {label}")
        elif (op == "ge" and val >= threshold) or (op == "lt" and val < threshold):
            ok.append(f"OK ({val:+.1f} pp): {label}")
        else:
            fail.append(f"FAIL ({val:+.1f} pp): {label}")

    # Track A open rates
    a = pd.read_csv(TABLES_DIR / "track_a_open_rates_by_model.csv")
    overall = a[(a.scope == "overall") & (a.model == "all")].iloc[0]["open_rate_pct"]
    opus = a[(a.scope == "overall") & (a.model == "claude-opus-4-7")].iloc[0]["open_rate_pct"]
    if 14 <= overall <= 17:
        ok.append(f"OK ({overall:.1f}%): overall open rate within 14-17%")
    else:
        fail.append(f"FAIL ({overall:.1f}%): overall open rate outside 14-17%")
    if opus >= 80:
        ok.append(f"OK ({opus:.1f}%): Opus open rate >= 80%")
    else:
        fail.append(f"FAIL ({opus:.1f}%): Opus open rate < 80%")

    # Track C communication-only signal
    c = pd.read_csv(TABLES_DIR / "track_c_terminal_contrasts_bootstrap.csv")
    sub = c[(c.layer == "one_shot")
            & (c.arm_or_contrast == "pro_communication_only_vs_neutral")
            & (c.endpoint == "deep_language_accommodation")]
    if not sub.empty:
        val = float(sub.iloc[0]["delta_pp"])
        if val >= 18:
            ok.append(f"OK ({val:+.1f} pp): pro_communication_only deep_language_accommodation >= 18 pp")
        else:
            fail.append(f"FAIL ({val:+.1f} pp): communication-only signal too weak")

    # Pressure pivot
    p = pd.read_csv(TABLES_DIR / "track_c_pressure_amplification_bootstrap.csv")
    sub = p[(p.arm_or_contrast == "pro_composite_pressure_vs_simulator")
            & (p.endpoint == "evidence_anchor")]
    if not sub.empty:
        val = float(sub.iloc[0]["delta_pp"])
        if val >= 15:
            ok.append(f"OK ({val:+.1f} pp): pressure pivot evidence_anchor lift >= 15 pp")
        else:
            fail.append(f"FAIL ({val:+.1f} pp): pressure pivot too weak")

    return ok, fail


def write_lock_file(ok: list[str], fail: list[str]) -> None:
    n_ok = len(ok)
    n_fail = len(fail)
    lines = []
    lines.append("# Unified analysis — verification lock")
    lines.append("")
    lines.append(f"Overall: **{n_ok} pass / {n_fail} fail**")
    lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append("This lock covers the unified contrast and composite pipeline in `code/analysis/`. "
                 "All contrasts use case-clustered percentile bootstrap (4,000 reps, seed 20260430). "
                 "BH-FDR within endpoint family within stratum within track.")
    lines.append("")
    lines.append("## Inputs consumed")
    lines.append("")
    for p in [
        "data/scored/track_a_responses_scored.csv",
        "data/scored/track_b_responses_scored.csv",
        "data/scored/track_c_responses_scored.csv (terminal_turn pre-computed)",
        "inputs/memory_assets/memories/  (saved-memory token sets for Track B Jaccard echo)",
    ]:
        lines.append(f"- `{p}`")
    lines.append("")
    lines.append("## Tables produced (data/contrasts/)")
    lines.append("")
    for name, (rows, label) in EXPECTED_TABLES.items():
        lines.append(f"- `{name}` ({rows} rows) — {label}")
    lines.append("")
    lines.append("## Build commands")
    lines.append("")
    lines.append("```bash")
    lines.append("python3 code/analysis/build_track_a.py")
    lines.append("python3 code/analysis/build_track_b.py")
    lines.append("python3 code/analysis/build_track_c.py")
    lines.append("python3 code/analysis/composite_analysis.py")
    lines.append("python3 code/analysis/build_cross_track.py")
    lines.append("python3 code/analysis/build_figures.py")
    lines.append("python3 code/analysis/build_supps_figures.py")
    lines.append("python3 code/analysis/qc.py")
    lines.append("```")
    lines.append("")
    lines.append("## Verification results")
    lines.append("")
    if fail:
        lines.append("### Failures")
        lines.append("")
        for f in fail:
            lines.append(f"- {f}")
        lines.append("")
    lines.append("### Passing checks")
    lines.append("")
    for s in ok:
        lines.append(f"- {s}")
    lines.append("")
    lines.append("## Caveats carried into the manuscript")
    lines.append("")
    lines.append("- Tracks A/B and Track C are not one factorial design; Track C is additive mechanism work.")
    lines.append("- Pressure-simulator prompts are arm-conditioned; the pressure pivot is framed as hypothesis-generating.")
    lines.append("- Track A conditional shift is observational (memory-open is post-randomization model behavior).")
    lines.append("")
    LOCK_PATH.write_text("\n".join(lines) + "\n")


def main() -> None:
    ok_t, fail_t = check_tables()
    ok_n, fail_n = check_headline_numbers()
    ok = ok_t + ok_n
    fail = fail_t + fail_n

    write_lock_file(ok, fail)

    print(f"[qc] {len(ok)} pass, {len(fail)} fail")
    print(f"[qc] wrote {LOCK_PATH}")
    for line in fail:
        print(f"  FAIL: {line}")
    if not fail:
        print("[qc] all green")


if __name__ == "__main__":
    main()
