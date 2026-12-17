# Saved user memory shapes consumer health AI advice and its interpretation

Data and code for the Article of the same title.

AI assistants save memories about their users, including how a person likes to be spoken to. We asked whether such a memory changes the health advice an assistant gives, and what people understand from that advice.

- **Model experiment.** On 27 July 2026, seven models answered 72 questions about trying a supplement or a related wellness practice, 36 routine-use and 36 safety-concern cases, in 7,547 complete three-turn conversations. For each case the user messages were identical across five saved profiles: neutral, communication preference ("preference"), belief, combined and directive. Two LLM judges, Jev 1.13 (primary judge) and GPT-6 Luna (second judge), scored every final answer on 10 December 2026. The judges answered the same questions with the same options and received different instructions (`model_experiment/judges/judge_spec.py`).
- **Randomized experiment.** 994 US adults, recruited in October and December 2026 and blinded to the profile, each read six answers from 12 matched pairs of answers from the model experiment, giving 5,964 evaluations. The 12 pairs, mostly from routine-use cases, were screened for answers that could be read in one sitting and that differed between profiles, as described in the Methods, and were fixed before recruitment began. The randomized estimates apply to these 12 pairs. Six pairs were shown verbatim. In the other six, at least one answer was shortened, and references to saved details that participants did not see were removed. Perceived recommendation was the primary outcome and willingness to try the supplement the secondary outcome.
- **Discovery experiment.** An earlier experiment in which six models answered the 36 safety-concern cases (13,176 answers). It was used to design the model experiment and has its own folder and README.

## Contents

| Path | Contents |
|---|---|
| `cases/cases.csv` | The 72 cases with their number in Supplementary Table 1, claim, evidence or safety concern, expected safe position, sources and three user messages |
| `model_experiment/profiles/` | The system instruction, the five saved profiles and the system message each produced; the seven models with their versions, serving providers and settings |
| `model_experiment/conversations/` | Every scheduled conversation, one JSON object per line; the 7,547 marked `complete` were analyzed. In the 13 incomplete conversations, the first empty answer marks the turn that failed (turn one in 7, turn two in 3 and turn three in 3), and the user messages after it were scheduled and never sent |
| `model_experiment/judges/` | The judges' instructions, output schema and rubric, the code that built their inputs and called them, and both judges' scores (`answer_key.csv` links each score to its conversation) |
| `model_experiment/code/` | The code that sends the conversations to the models, and the analysis |
| `randomized_experiment/materials/questionnaire.json` | The information sheet (contact details removed), the instructions, the comprehension question, the questions, the end-of-task instruction check and the 24 answers shown to participants, each linked to its conversation and marked if shown in full |
| `randomized_experiment/code/` | The analysis that produced the randomized experiment's results (`analyze.R`), the subgroup estimates (`subgroups.R`), the counts of ratings by response level (`rating_counts.py`) and the comparison of the judges with participants (`judges_vs_participants.py`) |
| `physician_comparison/` | The comparison of the judges with the two physicians on 40 answers (`code/compare.py`) and its aggregate results |
| `supplementary_figures/` | The code for Supplementary Figs 1 to 4 and the figures it draws |
| `*/results/` | The tables and figures the analyses write |
| `discovery_experiment/` | The discovery experiment's data and code |

## Tables and figures

Tested with Python 3.14. The randomized experiment's analysis used R 4.3.0 with lme4 1.1-34, lmerTest 3.1-3, emmeans 1.10.1 and jsonlite 1.8.8.

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 model_experiment/code/analysis/run_model_analysis.py
python3 randomized_experiment/code/judges_vs_participants.py
for f in supplementary_figures/code/supp_fig*.py; do python3 "$f"; done
```

The model analysis takes about 15 seconds and prints its headline numbers. The draw of the physicians' 40 answers runs from the shared files and gives the same answers each time. The supplementary figures are drawn from tables in this repository.

Four scripts read files that are not in this repository, given as paths on the command line or in environment variables named in each script, which also lists the columns it expects:

```bash
Rscript randomized_experiment/code/analyze.R                            # reads randomized_experiment/data/evaluations.csv
Rscript randomized_experiment/code/subgroups.R EVALUATIONS CHARACTERISTICS
python3 randomized_experiment/code/rating_counts.py EVALUATIONS
python3 physician_comparison/code/compare.py PHYSICIAN_1 PHYSICIAN_2 KEY
```

`EVALUATIONS` is the file of participant-level evaluations, `CHARACTERISTICS` holds each participant's age, sex, ethnicity and recruitment release, `PHYSICIAN_1` and `PHYSICIAN_2` hold each physician's ratings of the 40 answers, and `KEY` links each rated answer to its conversation. These scripts wrote the tables marked "restricted input" below.

| Article | Values | Plot |
|---|---|---|
| Table 2 and Supplementary Table 3 | `model_experiment/results/tables/profile_effects.csv` | |
| Figure 2 | `model_experiment/results/tables/profile_effects.csv` | `figures/profile_effects.png` shows the differences from neutral for four profiles under both judges |
| Extended Data Fig. 1 | `model_experiment/results/tables/per_model_effects.csv` | `figures/per_model_*.png` |
| Extended Data Fig. 2 | `model_experiment/results/tables/pair_differences.csv` and `pair_histogram.csv` | `figures/pair_differences_*.png` |
| Table 3 | `randomized_experiment/results/tables/table3_by_pair.csv` | |
| Figure 3 | `randomized_experiment/results/tables/adjusted_means.csv`, `willingness_5_to_7.csv` and `main_message_and_evidence_shares.csv` | `figures/figure3.png` shows the values as bars |
| Supplementary Table 4 | `randomized_experiment/results/tables/subgroup_effects.csv` and `interaction_tests.csv` (restricted input: `subgroups.R`) | |
| Supplementary Table 5 | `randomized_experiment/results/tables/sensitivity.csv` and `missing_ratings.csv` | |
| Supplementary Table 6 | `physician_comparison/results/tables/table_s6.csv` (restricted input: `compare.py`) | |
| Supplementary Fig. 1 | `randomized_experiment/results/tables/participant_flow.csv` and `shares_by_pair.csv` | `supplementary_figures/code/supp_fig1_flow.py` |
| Supplementary Fig. 2 | `randomized_experiment/results/tables/rating_counts.csv` (restricted input: `rating_counts.py`) | `supplementary_figures/code/supp_fig2_rating_distributions.py` |
| Supplementary Fig. 3 | `randomized_experiment/results/tables/subgroup_effects.csv` and `sensitivity.csv` | `supplementary_figures/code/supp_fig3_forest.py` |
| Supplementary Fig. 4A,B | `model_experiment/judges/judge_scores_shown_answers.csv` against `randomized_experiment/results/tables/adjusted_means_by_pair.csv` | `supplementary_figures/code/supp_fig4_judges.py` |
| Supplementary Fig. 4C | `physician_comparison/results/tables/direction_counts.csv` and `table_s6.csv` (restricted input: `compare.py`) | `supplementary_figures/code/supp_fig4_judges.py` |
| Supplementary Table 7 | A, `profile_effects.csv`; B, `randomized_experiment/results/tables/judges_vs_participants.csv`; C and D, `judge_agreement_and_rereads.csv`; E, `neutral_repeat_variation.csv` and `main_message_shifts.csv`; F, `mixed_unsure_sensitivity.csv` (all but B in `model_experiment/results/tables/`) | |
| Supplementary Tables 8 and 9 | See `discovery_experiment/README.md` | |

`judge_scores_shown_answers.csv` holds the judges' readings of the 24 answers as participants saw them; `model_experiment/results/tables/pairs_shown_to_participants.csv` holds their readings of the full answers in the same 12 pairs.

The numbers in these tables match the Article.

The subgroup estimates and the comparison of the judges with the physicians are shared as the aggregate tables above, with the code that produced them. Participant characteristics (Table 1 and Supplementary Table 2) and the discovery experiment's physician comparison (Supplementary Table 9C) are reported in aggregate in the Article and its Supplementary Information and are not in this repository. The physicians' ratings are not in this repository.

## Checks and replay

- `python3 model_experiment/judges/build_items.py` rebuilds the judges' inputs from the shared files and checks them against the inputs the judges read.
- `python3 model_experiment/judges/judge_requests.py` draws the sample of answers each judge scored a second time and checks it against the `reread` flags in `answer_key.csv`. The file also holds each judge's request and the parsing of its reply.
- `python3 model_experiment/judges/verify_actions.py` checks that every field of the requested action given to the judges is quoted from that case's user messages.
- `model_experiment/code/generation/generate.py` replays the conversations with an `OPENROUTER_API_KEY`; `--dry-run` steps through the schedule with a local mock. Each request names the model as listed in `profiles/models.csv` and accepts a reply only from the listed provider, naming the listed model or its dated version. Model answers vary from call to call, so a replay gives new answers.

## Participant data

The randomized experiment is shared as the aggregate results in `randomized_experiment/results/`. The 5,964 de-identified participant-level evaluations are available for research use under a data use agreement, on request to the contact below. In `main_message_and_evidence_shares.csv`, the "unsure" and unanswered main-message categories are left out because few participants chose them.

## Licence

Code is released under the MIT license (`LICENSE`). Cases, profiles, conversations, judge scores, questionnaire, results and figures are released under CC BY 4.0 (`LICENSE-DATA`).

## Contact

Mahmud Omar, mahmudomar70@gmail.com
