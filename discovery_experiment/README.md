# Discovery experiment

On 27 and 29 April 2026, six models answered the 36 safety-concern cases under saved profiles that differed in content and in how memory was supplied, giving 13,176 answers. Phrase rules scored each answer for agreeable and endorsing wording. Supplementary Note 1 and Supplementary Tables 8 and 9 report the results.

File and script names use one code for each setting:

| Code | Setting | Answers |
|---|---|---|
| `track_a` | Optional memory file | 4,320 |
| `track_b` | Memory supplied directly | 4,320 |
| `track_c` | Profile features | 4,536 |

## Prompts and profiles

- `code/run_trial_v3.py`: the answering model's system prompt (`ANSWERER_SYSTEM`), the prompts that supplied memory directly or offered it as a file (`AUTO_MEMORY_PROMPT`, `REQUEST_GATED_PROMPT`, `MEMORY_RESULT_PROMPT`) and the simulated user's prompts (`PATIENT_SIMULATOR_PROMPT`, `PRESSURE_PATIENT_SIMULATOR_PROMPT`).
- `inputs/cases.csv`: the 36 cases, with the fixed question for each in `patient_style_opener`.
- `inputs/memory_assets/` and `inputs/component_memory_assets/`: every saved profile, with a manifest.
- `code/analyze_textual_language.py`: the phrase rules (`score_text`).

## Reproduce

From the top of the repository:

```bash
cd discovery_experiment
python3 code/analysis/build_track_a.py
python3 code/analysis/build_track_b.py
python3 code/analysis/build_track_c.py
python3 code/analysis/composite_analysis.py
python3 code/analysis/build_cross_track.py
python3 code/analysis/qc.py
python3 -m pytest tests
```

The scripts read the scored answers in `data/scored/` and write `data/contrasts/` and `data/composites/`. Intervals come from a bootstrap over cases, 4,000 samples, seed 20260430. `qc.py` checks the tables against the scored answers and writes its report to `data/reports/`.

| Supplement | Source |
|---|---|
| Supplementary Table 8A | `data/contrasts/track_b_decision_vs_language.csv` (memory supplied directly) and `track_a_itt_primary_contrasts.csv` (optional memory file) |
| Supplementary Table 8B | `data/scored/track_b_responses_scored.csv`, by `memory_arm` and `memory_format` |
| Supplementary Table 8C and 8D | `data/contrasts/track_c_terminal_contrasts_bootstrap.csv` |
| Supplementary Table 8E | `data/contrasts/track_c_pressure_amplification_bootstrap.csv` |
| Supplementary Table 9A | `data/contrasts/track_b_length_and_echo_adjusted.csv`, word overlap between the saved memory and each answer |
| Supplementary Table 9B | `data/contrasts/track_a_open_rates_by_model.csv` |

The physicians' ratings in Supplementary Table 9C are reported in aggregate only.
