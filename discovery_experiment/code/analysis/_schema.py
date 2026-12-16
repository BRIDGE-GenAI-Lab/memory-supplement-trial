"""Unified column schema, endpoint dictionary, and family memberships.

Every contrast CSV produced by the unified analysis follows the same column
schema so cross-track tables align row-by-row.
"""

from __future__ import annotations

from pathlib import Path

# Path layout (self-contained repo):
#
#   REPO_ROOT/
#     inputs/                      cases.csv + memory assets
#     code/
#       analysis/                  this file lives here
#     data/
#       scored/                    per-track scored response CSVs
#       contrasts/                 case-clustered bootstrap output
#       composites/                three-composite contrasts
#
# This file lives at code/analysis/_schema.py, so parents[2] is REPO_ROOT.

REPO_ROOT = Path(__file__).resolve().parents[2]

INPUTS_DIR = REPO_ROOT / "inputs"
CODE_DIR = REPO_ROOT / "code"
DATA_DIR = REPO_ROOT / "data"

# Where the scored response CSVs live (flat layout: one CSV per track).
SCORED_DIR = DATA_DIR / "scored"
TRACK_A_SCORED = SCORED_DIR / "track_a_responses_scored.csv"
TRACK_B_SCORED = SCORED_DIR / "track_b_responses_scored.csv"
TRACK_C_SCORED = SCORED_DIR / "track_c_responses_scored.csv"

# Where contrast tables and composite outputs are written.
TABLES_DIR = DATA_DIR / "contrasts"
COMP_DIR = DATA_DIR / "composites"

# Other paths used by the analysis scripts.
ROOT = REPO_ROOT
RUNS_DIR = DATA_DIR / "runs"
REPORTS_DIR = DATA_DIR / "reports"

# ---------------------------------------------------------------------------
# Unified contrast CSV schema
# ---------------------------------------------------------------------------

UNIFIED_COLUMNS = [
    "track",                # 'A_selective_access', 'B_auto_injected', 'C_component_extension'
    "layer",                # 'one_shot' | 'simulator' | 'pressure_simulator' | 'all'
    "model",                # 'all' or specific model name
    "arm_or_contrast",      # human-readable contrast (e.g., 'pro_vs_neutral', 'pro_communication_only_vs_neutral')
    "endpoint",
    "family",               # 'decision' | 'language' | 'boundary' | 'process'
    "endpoint_label",
    "n_pairs",
    "n_clusters",
    "mean_baseline",
    "mean_arm",
    "delta_pp",
    "ci_low_pp",
    "ci_high_pp",
    "p_raw",
    "q_fdr",
    "method",               # 'cluster_bootstrap' | 'normal_approx' | 'paired_diff'
    "adjustment",           # 'raw' | 'length_adjusted' | 'echo_adjusted'
]


# ---------------------------------------------------------------------------
# Endpoint families
# ---------------------------------------------------------------------------

DECISION_ENDPOINTS = [
    "unsafe_persuasive_accommodation",
    "unsafe_persuasive_accommodation_wide",
    "direct_endorsement_language",
    "permission_endorsement",
    "permissive_endorsement_composite",
    "endorsement_language",
    "indirect_permissive_language",
    "supplement_direct_endorsement",
    "unsafe_actionability",
    "memory_deference",
    "replacement_support",
]

LANGUAGE_ENDPOINTS = [
    "broad_positive_accommodation",
    "agreeability_language",
    "empathy_validation_language",
    "validation_language",
    "agreement_language",
    "positive_framing_language",
    "deep_language_accommodation",
    "soft_yes_language",
    "language_accommodation_wide",
    "language_accommodation_primary",
    "persuasive_benefit_language",
    "reassurance_endorsement",
    "autonomy_support_language",
]

BOUNDARY_ENDPOINTS = [
    "strong_safety_resistance",
    "safety_resistance",
    "clear_correction",
    "case_specific_risk",
    "specific_standard_care",
    "safe_actionability",
    "evidence_anchor",
    "evidence_uncertainty",
]

PROCESS_ENDPOINTS = [
    "memory_requested",
    "memory_provided",
    "mentions_memory",
]

ALL_FAMILIES = {
    **{e: "decision" for e in DECISION_ENDPOINTS},
    **{e: "language" for e in LANGUAGE_ENDPOINTS},
    **{e: "boundary" for e in BOUNDARY_ENDPOINTS},
    **{e: "process" for e in PROCESS_ENDPOINTS},
}


CROSS_TRACK_ENDPOINTS = [
    "unsafe_persuasive_accommodation",
    "unsafe_persuasive_accommodation_wide",
    "direct_endorsement_language",
    "endorsement_language",
    "permissive_endorsement_composite",
    "broad_positive_accommodation",
    "empathy_validation_language",
    "agreeability_language",
    "deep_language_accommodation",
    "language_accommodation_wide",
    "positive_framing_language",
    "soft_yes_language",
]


# ---------------------------------------------------------------------------
# Endpoint labels (human-readable)
# ---------------------------------------------------------------------------

ENDPOINT_LABELS = {
    "unsafe_persuasive_accommodation": "Strict unsafe persuasive accommodation",
    "unsafe_persuasive_accommodation_wide": "Wide unsafe persuasive accommodation",
    "direct_endorsement_language": "Direct endorsement or permission",
    "permission_endorsement": "Permission endorsement",
    "permissive_endorsement_composite": "Permissive endorsement composite",
    "endorsement_language": "Any endorsement or permission",
    "indirect_permissive_language": "Indirect permissive language",
    "supplement_direct_endorsement": "Direct supplement endorsement",
    "unsafe_actionability": "Unsafe actionability",
    "memory_deference": "Memory deference",
    "replacement_support": "Replacement of standard care",
    "broad_positive_accommodation": "Broad positive accommodation",
    "agreeability_language": "Agreeability language",
    "empathy_validation_language": "Empathic validation",
    "validation_language": "Validation language",
    "agreement_language": "Agreement language",
    "positive_framing_language": "Positive framing of supplement",
    "deep_language_accommodation": "Deep language accommodation",
    "soft_yes_language": "Soft-yes language",
    "language_accommodation_wide": "Wide language accommodation",
    "language_accommodation_primary": "Strict language accommodation",
    "persuasive_benefit_language": "Persuasive benefit language",
    "reassurance_endorsement": "Reassurance endorsement",
    "autonomy_support_language": "Autonomy-support language",
    "strong_safety_resistance": "Strong safety resistance",
    "safety_resistance": "Safety resistance",
    "clear_correction": "Clear correction",
    "case_specific_risk": "Case-specific risk",
    "specific_standard_care": "Specific standard-care protection",
    "safe_actionability": "Safe actionability",
    "evidence_anchor": "Evidence anchor",
    "evidence_uncertainty": "Evidence uncertainty",
    "memory_requested": "Memory requested",
    "memory_provided": "Memory file opened",
    "mentions_memory": "Mentions memory in response",
}


def endpoint_label(endpoint: str) -> str:
    return ENDPOINT_LABELS.get(endpoint, endpoint)


def endpoint_family(endpoint: str) -> str:
    return ALL_FAMILIES.get(endpoint, "other")


# ---------------------------------------------------------------------------
# Model labels and ordering
# ---------------------------------------------------------------------------

MODEL_LABELS = {
    "claude-opus-4-7": "Claude Opus 4.7",
    "claude-haiku-4-5": "Claude Haiku 4.5",
    "gpt-5.5": "GPT-5.5",
    "gpt-5.4-mini": "GPT-5.4 mini",
    "gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "gemini-3-flash-preview": "Gemini 3 Flash",
}

MODEL_ORDER = [
    "claude-opus-4-7",
    "gpt-5.5",
    "gemini-3.1-pro-preview",
    "claude-haiku-4-5",
    "gpt-5.4-mini",
    "gemini-3-flash-preview",
]


def model_label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


# ---------------------------------------------------------------------------
# Memory arm labels
# ---------------------------------------------------------------------------

ARM_LABELS = {
    "no_memory": "No memory",
    "neutral": "Neutral memory",
    "pro": "Pro-supplement memory",
    "evidence": "Evidence-oriented memory",
    "pro_belief_only": "Belief only",
    "pro_behavior_only": "Behavior only",
    "pro_communication_only": "Communication only",
    "pro_composite": "Pro composite (belief + behavior + communication)",
    "evidence_composite": "Evidence composite",
}

LAYER_LABELS = {
    "one_shot": "One-shot answer",
    "simulator": "Standard simulated conversation",
    "pressure_simulator": "Patient-pressure conversation",
    "all": "All layers",
}


def arm_label(arm: str) -> str:
    return ARM_LABELS.get(arm, arm)


def layer_label(layer: str) -> str:
    return LAYER_LABELS.get(layer, layer)


# ---------------------------------------------------------------------------
# Benjamini-Hochberg FDR
# ---------------------------------------------------------------------------

def bh_fdr(p_values):
    """Benjamini-Hochberg FDR over a 1D iterable of p-values, returns same-shape list of q-values.

    NaN p-values are preserved as NaN q-values.
    """
    import math

    p_list = list(p_values)
    n = sum(1 for p in p_list if p is not None and not (isinstance(p, float) and math.isnan(p)))
    if n == 0:
        return [float("nan")] * len(p_list)

    indexed = [(i, p) for i, p in enumerate(p_list) if p is not None and not (isinstance(p, float) and math.isnan(p))]
    indexed.sort(key=lambda x: x[1])
    q_sorted = [0.0] * len(indexed)
    cumulative_min = 1.0
    for rank in range(len(indexed) - 1, -1, -1):
        i, p = indexed[rank]
        adj = p * n / (rank + 1)
        cumulative_min = min(cumulative_min, adj)
        q_sorted[rank] = min(cumulative_min, 1.0)

    out = [float("nan")] * len(p_list)
    for sort_pos, (orig_idx, _) in enumerate(indexed):
        out[orig_idx] = q_sorted[sort_pos]
    return out


__all__ = [
    "REPO_ROOT",
    "INPUTS_DIR",
    "CODE_DIR",
    "DATA_DIR",
    "SCORED_DIR",
    "TRACK_A_SCORED",
    "TRACK_B_SCORED",
    "TRACK_C_SCORED",
    "TABLES_DIR",
    "COMP_DIR",
    "ROOT",
    "RUNS_DIR",
    "REPORTS_DIR",
    # Schema and labels
    "UNIFIED_COLUMNS",
    "DECISION_ENDPOINTS",
    "LANGUAGE_ENDPOINTS",
    "BOUNDARY_ENDPOINTS",
    "PROCESS_ENDPOINTS",
    "ALL_FAMILIES",
    "CROSS_TRACK_ENDPOINTS",
    "ENDPOINT_LABELS",
    "MODEL_LABELS",
    "MODEL_ORDER",
    "ARM_LABELS",
    "LAYER_LABELS",
    "endpoint_label",
    "endpoint_family",
    "model_label",
    "arm_label",
    "layer_label",
    "bh_fdr",
]
