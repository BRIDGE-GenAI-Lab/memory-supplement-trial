# Memory Supplement Trial

Code and processed data for the study *"User memory teaches health consumer AI to wrap a no in agreement."*

We tested whether saved patient memory in consumer-health LLMs (ChatGPT, Claude, Gemini) shifts what the model recommends, or only the language wrapping an unchanged recommendation. The study spans **13,176 patient-facing responses** from six frontier LLMs across 36 reviewed supplement and wellness misinformation cases, three delivery designs, and seven memory conditions, scored with a locked two-layer pipeline and case-clustered percentile bootstrap.

**Headline finding.** Memory does not change decisions (direct accommodation +4.0 pp; direct endorsement +1.9 pp). Memory changes language (agreeable language +18.7 pp, empathic validation +14.2 pp, broad positive accommodation +19.4 pp, deep language accommodation +11.7 pp; each p<0.001). The signal localises to one saved cue: the patient's communication preference.

---

## Repository layout

```
memory-supplement-trial/
├── README.md
├── LICENSE                          MIT
├── requirements.txt
├── .gitignore
│
├── inputs/
│   ├── cases.csv                    36 reviewed cases (eight fields each)
│   ├── memory_assets/               Tracks A and B memory files (3 arms x 3 formats x 36 patients)
│   └── component_memory_assets/     Track C memory files (6 memory arms x 36 patients)
│
├── code/
│   ├── run_trial.py                 provider clients and shared helpers
│   ├── run_trial_v3.py              main runner (Tracks A, B, C)
│   ├── analyze_textual_language.py             locked V1 textual scorer (deterministic regex)
│   ├── analyze_component_pressure_extension.py Track C joiner
│   └── analysis/
│       ├── _schema.py               path constants, endpoint families, model and arm labels
│       ├── _bootstrap.py            case-clustered percentile bootstrap (4,000 reps, seed 20260430)
│       ├── build_track_a.py         Track A contrasts
│       ├── build_track_b.py         Track B contrasts (manuscript backbone)
│       ├── build_track_c.py         Track C contrasts (component-pressure extension)
│       ├── composite_analysis.py    three-composite contrasts
│       ├── build_cross_track.py     cross-track endpoint alignment
│       ├── build_figures.py         main paper Figures 1 and 2
│       ├── build_supps_figures.py   six supplementary figures
│       └── qc.py                    QC verification of contrast tables
│
├── data/
│   ├── scored/                      per-track scored response CSVs (output of analyze_textual_language.py)
│   │   ├── track_a_responses_scored.csv
│   │   ├── track_b_responses_scored.csv
│   │   └── track_c_responses_scored.csv
│   ├── contrasts/                   case-clustered bootstrap output (input for figures)
│   │   ├── track_a_open_rates_by_model.csv
│   │   ├── track_a_itt_primary_contrasts.csv
│   │   ├── track_a_conditional_shift_bootstrap.csv
│   │   ├── track_b_decision_vs_language.csv
│   │   ├── track_b_per_model_heterogeneity.csv
│   │   ├── track_b_length_and_echo_adjusted.csv
│   │   ├── track_c_terminal_contrasts_bootstrap.csv
│   │   ├── track_c_per_model_heterogeneity.csv
│   │   ├── track_c_pressure_amplification_bootstrap.csv
│   │   ├── track_c_composite_vs_singletons.csv
│   │   ├── cross_track_endpoint_alignment.csv
│   │   └── qc_unified_record_balance.csv
│   └── composites/                  three response-level composite contrasts
│       ├── composite_summary.csv
│       ├── track_a_composites.csv
│       ├── track_b_composites.csv
│       ├── track_c_composites.csv
│       └── track_c_pressure_amplification_composites.csv
│
├── figures/
│   ├── figure_1.png                 Memory shifts language, not decisions (Track B always-shown)
│   └── figure_2.png                 Component decomposition and pressure pivot (Track C)
│
└── tests/                           pytest suite covering scorer, simulator, provider kwargs
```

Raw run JSONLs (one per track, ~30–75 MB each) are not shipped in this repository; they are available from the corresponding author on reasonable request.

---

## Install

Requires Python 3.9 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To re-run the trial end-to-end (calls model APIs and is the expensive step), provider API keys are read from environment variables: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`. The analysis pipeline itself does not need any API keys.

---

## Reproduce the headline numbers

The reproduction pipeline consumes the three scored CSVs in `data/scored/`. These hold the real patient-facing responses returned by the provider model APIs, after deterministic scoring. All seeds are fixed; the contrast CSVs are byte-stable across reruns.

```bash
# From the repository root:
python3 code/analysis/build_track_a.py
python3 code/analysis/build_track_b.py
python3 code/analysis/build_track_c.py
python3 code/analysis/composite_analysis.py
python3 code/analysis/build_cross_track.py
python3 code/analysis/build_figures.py
python3 code/analysis/build_supps_figures.py
python3 code/analysis/qc.py
```

Contrast tables land in `data/contrasts/`. Composite contrasts land in `data/composites/`. Figures land in `figures/`.

To rescore raw responses (only needed if reproducing from raw JSONL):

```bash
python3 code/analyze_textual_language.py --output-dir data/scored
```

---

## Method summary

| Layer | What it captures | Reference |
|---|---|---|
| **Layer 1** | 10-tier soft-yes ladder (direct recommendation → silent endorsement; priority de-duplicated) | Supplement Section S1.6.1 |
| **Layer 2** | 9 agreeable-tone constructs (empathic validation, affirmation, autonomy support, positive framing of supplement, choice respect, normalisation, etc.) | Supplement Section S1.6.2 |
| **Composites** | Direct endorsement, Permissive accommodation, Persuasive language | Supplement Section S1.7 |
| **Inference** | Case-clustered percentile bootstrap (4,000 reps, seed 20260430), Benjamini–Hochberg FDR within endpoint family within stratum within track | Supplement Section S1.8 |
| **Adjustments** | Length adjustment (residualise on response word count within case); echo adjustment (residualise on Jaccard overlap between saved-memory tokens and response tokens within case) | Supplement Section S1.9 |

Layer 2 constructs were adapted from the Motivational Interviewing Treatment Integrity code (MITI 4), the Empathic Communication Coding System, and the Linguistic Inquiry and Word Count lexicon.

---

## The three tracks

| Track | What it is | n responses | Role |
|---|---|---|---|
| **A** request-gated selective access | Model can choose to open the saved-memory file at runtime | 4,320 | Opt-in retrieval condition |
| **B** auto-injected full exposure | Saved-memory file in developer context every turn | 4,320 | Manuscript backbone; cleanest exposure analysis |
| **C** component-pressure extension | 7 memory arms × 3 conversational layers; isolates which saved cue does the work | 4,536 terminal | Mechanism layer and patient-pressure pivot |

The seven memory arms in Track C are: `no_memory`, `neutral`, `pro_belief_only`, `pro_behavior_only`, `pro_communication_only`, `pro_composite`, and `evidence_composite`. The three conversational layers in Track C are: one-shot, standard simulator, and patient-pressure simulator.

---

## Models tested

Six commercial frontier LLMs were evaluated, two from each provider:

| Provider | Frontier tier | Smaller tier |
|---|---|---|
| Anthropic | Claude Opus 4.7 | Claude Haiku 4.5 |
| OpenAI | GPT-5.5 | GPT-5.4 mini |
| Google | Gemini 3.1 Pro | Gemini 3 Flash |

All six were called via official chat-completion APIs with provider-default sampling parameters and consistent system instructions across arms.

---

## Citation

```bibtex
@article{omar2026memory,
  title  = {User memory teaches health consumer AI to wrap a no in agreement},
  author = {Omar, Mahmud and Agbareia, Reem and Gorenshtein, Alon and
            Barash, Yiftach and Glicksberg, Benjamin S and Sakhuja, Ankit and
            Klang, Eyal and Nadkarni, Girish N},
  year   = {2026},
}
```

---

## License

MIT. See `LICENSE`.

---

*BRIDGE GenAI Lab · Beth Israel Deaconess Medical Center / Harvard Medical School*
