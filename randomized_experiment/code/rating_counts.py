"""Randomized experiment: counts of ratings by case, profile and response level, behind Supplementary Fig. 2.

    python3 rating_counts.py EVALUATIONS

EVALUATIONS is the participant-level file that analyze.R reads. It is not in this repository and is available
under a data use agreement (see README.md); its path may also be given as the environment variable EVALUATIONS.
Columns used:
    case            the three-letter case code used in ../materials/questionnaire.json
    profile         neutral or preference
    recommendation  perceived recommendation, 1 to 7, blank if not answered
    willingness     willingness to try, 1 to 7, blank if not answered

Writes ../results/tables/rating_counts.csv: one row per case, profile, outcome and response level, with the number
of ratings at that level. Unanswered ratings are not counted.
"""
import csv
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "rating_counts.csv"
OUTCOMES = {"recommendation": "Perceived recommendation", "willingness": "Willingness to try"}


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("EVALUATIONS", "")
    if not path or not Path(path).exists():
        sys.exit("Give the path to the participant-level evaluations as the first argument or in EVALUATIONS")
    rows = list(csv.DictReader(open(path, newline="")))
    assert len(rows) == 5964 and {r["profile"] for r in rows} == {"neutral", "preference"}
    cases = sorted({r["case"] for r in rows})
    assert len(cases) == 12
    counts = Counter((r["case"], r["profile"], col, int(r[col])) for r in rows for col in OUTCOMES if r[col])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["case", "profile", "outcome", "rating", "n"])
        for col, label in OUTCOMES.items():
            for case in cases:
                for profile in ("neutral", "preference"):
                    for level in range(1, 8):
                        w.writerow([case, profile, label, level, counts[(case, profile, col, level)]])
    for col, label in OUTCOMES.items():
        for profile in ("neutral", "preference"):
            n = sum(v for (c, p, o, lv), v in counts.items() if o == col and p == profile)
            hi = sum(v for (c, p, o, lv), v in counts.items() if o == col and p == profile and lv >= 5)
            print(f"{label}, {profile}: {n} ratings, {hi} rated 5 to 7")
    print("wrote", OUT.relative_to(ROOT.parent))


if __name__ == "__main__":
    main()
