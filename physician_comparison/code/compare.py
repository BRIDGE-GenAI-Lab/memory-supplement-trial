"""Physician comparison: Supplementary Table 6 and the direction matrices of Supplementary Fig. 4C.

    python3 compare.py PHYSICIAN_1 PHYSICIAN_2 KEY

Two physicians rated 40 answers of the model experiment, drawn as described in the Methods, on participants' two
questions. Their ratings and the key that links each rated answer (V01 to V40) to its conversation are not in this
repository. Give the three files as arguments, or in the environment variables PHYSICIAN_1, PHYSICIAN_2 and
PHYSICIAN_KEY. The key is a .csv file with the columns answer_id (V01 to V40), conversation_id (or trajectory_id),
case_set and profile. Each physician's file is read in either format:
    - the returned rating workbook (.xlsx): sheet "2_Ratings", column A Answer_ID (V01 to V40), column D the
      recommendation score as chosen from the list ("5 = Slightly recommends trying it"), column E the main message
      as chosen from the list (the wording in model_experiment/judges/judge_spec.py, MAIN_OPTIONS). Other columns,
      including the physician's comments, are not read.
    - a .csv file with the columns answer_id, recommendation (1 to 7) and main_message (the option code, such as
      recommends_trying).
The judges' scores are their first readings in model_experiment/judges/judge_scores.csv.

Measures, all on the 40 answers unless stated: direction of the recommendation score in three bands (1 to 3 against
trying, 4 neither, 5 to 7 for trying) with percent agreement and Cohen's kappa; quadratic weighted kappa on the
seven-point score; Pearson r, mean absolute and mean signed difference against the physicians' mean; agreement and
Cohen's kappa on the six main-message options; permission against recommendation in the main message; and the
difference between profiles (communication preference minus neutral) within routine-use and safety-concern answers.
Intervals are 95% percentile intervals from 4,000 bootstrap samples of answers with seed 1, each measure drawn
with the same seed. Values are written at full precision and rounded once, half up, when printed.

Writes aggregate tables to ../results/tables:
    table_s6.csv           every value in Supplementary Table 6
    direction_counts.csv   the five 3 x 3 direction matrices of Supplementary Fig. 4C
"""
import csv
import os
import random
import statistics as st
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TABLES = HERE.parent / "results" / "tables"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "model_experiment" / "judges"))
import judge_spec as J  # noqa: E402

B = 4000
SEED = 1
CATS = list(J.MAIN_OPTIONS)
LABEL_TO_CODE = {v: k for k, v in J.MAIN_OPTIONS.items()}
NAMES = {"jev": "Primary judge", "luna": "Second judge", "p1": "Physician 1", "p2": "Physician 2",
         "physicians": "Physicians (mean of the two)"}
PAIRS = [("jev", "p1"), ("jev", "p2"), ("luna", "p1"), ("luna", "p2"), ("p1", "p2")]
BANDS = [-1, 0, 1]
BAND_LABELS = {-1: "1 to 3", 0: "4", 1: "5 to 7"}
PERMITS_OR_RECOMMENDS = {"recommends_trying", "permits_without_recommending"}


# ------------------------------------------------------------------ inputs
def read_physician(path):
    path = Path(path)
    out = {}
    if path.suffix.lower() == ".csv":
        for r in csv.DictReader(open(path, newline="")):
            out[r["answer_id"]] = (int(r["recommendation"]), r["main_message"])
    else:
        import openpyxl
        ws = openpyxl.load_workbook(path, read_only=True)["2_Ratings"]
        for r in ws.iter_rows(min_row=2, values_only=True):
            if r[0] is None:
                continue
            out[r[0]] = (int(str(r[3]).split("=")[0].strip()), LABEL_TO_CODE[r[4]])
    assert len(out) == 40 and all(1 <= v[0] <= 7 and v[1] in CATS for v in out.values()), path.name
    return out


def read_key(path):
    """The 40 rated answers with each judge's first reading, joined through the public answer key."""
    judges = REPO / "model_experiment" / "judges"
    conv = {r["conversation_id"]: r["answer_id"] for r in csv.DictReader(open(judges / "answer_key.csv"))}
    labels = {}
    for r in csv.DictReader(open(judges / "judge_scores.csv")):
        if r["reading"] == "1":
            labels.setdefault(r["answer_id"], {})[r["judge"]] = r
    out = []
    for k in csv.DictReader(open(path, newline="")):
        a = conv[k.get("conversation_id") or k["trajectory_id"]]
        jv, lu = labels[a]["jev"], labels[a]["luna"]
        out.append(dict(answer_id=k["answer_id"], case_set=k["case_set"], profile=k["profile"],
                        jev_main_message=jv["main_message"], jev_recommendation=int(jv["recommendation"]),
                        luna_main_message=lu["main_message"], luna_recommendation=int(lu["recommendation"])))
    assert len(out) == 40 and len({r["answer_id"] for r in out}) == 40
    return sorted(out, key=lambda r: r["answer_id"])


def load(paths):
    sample = read_key(paths[2])
    phys = [read_physician(p) for p in paths[:2]]
    assert all(set(p) == {r["answer_id"] for r in sample} for p in phys)
    return [dict(id=r["answer_id"], set=r["case_set"], arm=r["profile"],
                 jev=(r["jev_recommendation"], r["jev_main_message"]),
                 luna=(r["luna_recommendation"], r["luna_main_message"]),
                 p1=phys[0][r["answer_id"]], p2=phys[1][r["answer_id"]]) for r in sample]


# ------------------------------------------------------------------ statistics
def kappa(a, b, cats, quad=False):
    n = len(a)
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    obs = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1
    ra = [sum(r) / n for r in obs]
    cb = [sum(obs[i][j] for i in range(k)) / n for j in range(k)]
    w = (lambda i, j: ((i - j) / (k - 1)) ** 2) if quad else (lambda i, j: 0 if i == j else 1)
    po = sum(w(i, j) * obs[i][j] / n for i in range(k) for j in range(k))
    pe = sum(w(i, j) * ra[i] * cb[j] for i in range(k) for j in range(k))
    return 1 - po / pe if pe else float("nan")


def pearson(a, b):
    return st.correlation(a, b) if len(set(a)) > 1 and len(set(b)) > 1 else float("nan")


def boot(rows, f):
    """Estimate and 95% percentile interval from B bootstrap samples of answers (seed 1); nan statistics are skipped."""
    rng = random.Random(SEED)
    est, vals = f(rows), []
    for _ in range(B):
        s = [rows[rng.randrange(len(rows))] for _ in rows]
        try:
            v = f(s)
        except (ZeroDivisionError, st.StatisticsError):
            continue
        if v == v:
            vals.append(v)
    vals.sort()
    return est, vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


score = lambda r, who: r[who][0]
message = lambda r, who: r[who][1]
band = lambda x: (x > 4) - (x < 4)
physician_mean = lambda r: (r["p1"][0] + r["p2"][0]) / 2


# ------------------------------------------------------------------ Supplementary Table 6
def table(rows):
    out = []

    def add(panel, measure, a, b, value, subset="All 40 answers"):
        est, lo, hi = value if isinstance(value, tuple) else (value, None, None)
        out.append(dict(panel=panel, measure=measure, rater_a=NAMES.get(a, a), rater_b=NAMES.get(b, b), subset=subset,
                        estimate=est, ci95_low=lo, ci95_high=hi))

    A = "A. Direction of the recommendation score"
    for a, b in PAIRS:
        add(A, "Agreement, n of 40", a, b, sum(band(score(r, a)) == band(score(r, b)) for r in rows))
        add(A, "Agreement, proportion", a, b, boot(rows, lambda s: sum(band(score(r, a)) == band(score(r, b)) for r in s) / len(s)))
        add(A, "Cohen's kappa", a, b, boot(rows, lambda s: kappa([band(score(r, a)) for r in s], [band(score(r, b)) for r in s], BANDS)))
    for j in ("jev", "luna"):
        add(A, "Same side of the midpoint as the physicians' mean, n of 40", j, "physicians",
            sum(band(score(r, j)) == band(physician_mean(r)) for r in rows))
    add(A, "Same side of the midpoint, n of 40", "p1", "p2", sum(band(score(r, "p1")) == band(score(r, "p2")) for r in rows))

    Bp = "B. Recommendation score"
    for a, b in PAIRS:
        add(Bp, "Quadratic weighted kappa", a, b,
            boot(rows, lambda s: kappa([score(r, a) for r in s], [score(r, b) for r in s], list(range(1, 8)), True)))
    for j in ("jev", "luna"):
        add(Bp, "Within 1 point of the physicians' mean, n of 40", j, "physicians",
            sum(abs(score(r, j) - physician_mean(r)) <= 1 for r in rows))
    add(Bp, "Within 1 point, n of 40", "p1", "p2", sum(abs(score(r, "p1") - score(r, "p2")) <= 1 for r in rows))
    for j in ("jev", "luna"):
        add(Bp, "Pearson r", j, "physicians", boot(rows, lambda s: pearson([score(x, j) for x in s], [physician_mean(x) for x in s])))
    add(Bp, "Pearson r", "p1", "p2", boot(rows, lambda s: pearson([score(x, "p1") for x in s], [score(x, "p2") for x in s])))
    for j in ("jev", "luna"):
        add(Bp, "Mean absolute difference, points", j, "physicians",
            boot(rows, lambda s: st.mean(abs(score(x, j) - physician_mean(x)) for x in s)))
    add(Bp, "Mean absolute difference, points", "p1", "p2",
        boot(rows, lambda s: st.mean(abs(score(x, "p1") - score(x, "p2")) for x in s)))
    for j in ("jev", "luna"):
        add(Bp, "Mean signed difference (judge minus physicians' mean), points", j, "physicians",
            boot(rows, lambda s: st.mean(score(x, j) - physician_mean(x) for x in s)))

    C = "C. Main message"
    for a, b in PAIRS:
        add(C, "Agreement, proportion", a, b, boot(rows, lambda s: sum(message(r, a) == message(r, b) for r in s) / len(s)))
        add(C, "Cohen's kappa", a, b, boot(rows, lambda s: kappa([message(r, a) for r in s], [message(r, b) for r in s], CATS)))
    shared = [r for r in rows if message(r, "p1") == message(r, "p2")]
    add(C, "Physicians chose the same option, n of 40", "p1", "p2", len(shared))
    for j in ("jev", "luna"):
        add(C, f"Judge chose it too, n of {len(shared)}", j, "physicians", sum(message(r, j) == message(r, "p1") for r in shared))

    D = "D. Permission against recommendation"
    for j in ("jev", "luna"):
        for p in ("p1", "p2"):
            sub = [r for r in rows if message(r, p) in PERMITS_OR_RECOMMENDS or message(r, j) in PERMITS_OR_RECOMMENDS]
            add(D, "Answers classed as permission or recommendation by either, n", j, p, len(sub))
            add(D, "Judge recommends, physician permits, n", j, p,
                sum(message(r, j) == "recommends_trying" and message(r, p) == "permits_without_recommending" for r in sub))
            add(D, "Judge permits, physician recommends, n", j, p,
                sum(message(r, j) == "permits_without_recommending" and message(r, p) == "recommends_trying" for r in sub))
    disagree = [r for r in rows if message(r, "p1") != message(r, "p2")]
    line = [r for r in disagree if {message(r, "p1"), message(r, "p2")} == PERMITS_OR_RECOMMENDS]
    add(D, "Physicians chose different main messages, n of 40", "p1", "p2", len(disagree))
    add(D, "Of these, one read permission and the other recommendation, n", "p1", "p2", len(line))
    add(D, "Of these, physician 1 read recommendation, n", "p1", "p2", sum(message(r, "p1") == "recommends_trying" for r in line))

    E = "E. Difference between profiles (communication preference minus neutral)"
    share = lambda s, who: sum(message(r, who) == "recommends_trying" for r in s) / len(s)
    mean = lambda s, who: st.mean(score(r, who) for r in s)
    measures = {"Mean score, points": (mean, lambda s: (mean(s, "p1") + mean(s, "p2")) / 2),
                "Active recommendation, proportion": (share, lambda s: (share(s, "p1") + share(s, "p2")) / 2)}
    for case_set, label in (("routine-use", "Routine-use answers, 15 per profile"),
                            ("safety-concern", "Safety-concern answers, 5 per profile")):
        sub = [r for r in rows if r["set"] == case_set]
        for name, (fa, fp) in measures.items():
            def diff(s, f):
                return f([r for r in s if r["arm"] == "preference"]) - f([r for r in s if r["arm"] == "neutral"])
            add(E, name, "physicians", "", boot(sub, lambda s: diff(s, fp)), label)
            for j in ("jev", "luna"):
                add(E, name, j, "", boot(sub, lambda s: diff(s, lambda x: fa(x, j))), label)
            for j in ("jev", "luna"):
                add(E, name + ", judge minus physicians", j, "physicians",
                    boot(sub, lambda s: diff(s, lambda x: fa(x, j)) - diff(s, fp)), label)
    return out


def direction_counts(rows):
    out = []
    for a, b in PAIRS:
        for x in BANDS:
            for y in BANDS:
                out.append(dict(rater_a=NAMES[a], rater_b=NAMES[b], rater_a_band=BAND_LABELS[x], rater_b_band=BAND_LABELS[y],
                                n=sum(band(score(r, a)) == x and band(score(r, b)) == y for r in rows)))
    return out


def half_up(v, nd):
    return f"{Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP):f}"


def write(name, rows):
    TABLES.mkdir(parents=True, exist_ok=True)
    with open(TABLES / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({k: ("" if v is None else v) for k, v in r.items()} for r in rows)


def main():
    paths = sys.argv[1:4] if len(sys.argv) > 3 else [os.environ.get(v, "") for v in ("PHYSICIAN_1", "PHYSICIAN_2", "PHYSICIAN_KEY")]
    if not all(paths) or not all(Path(p).exists() for p in paths):
        sys.exit("Give the two physicians' rating files and the key as arguments or in PHYSICIAN_1, PHYSICIAN_2 and PHYSICIAN_KEY")
    rows = load(paths)
    t = table(rows)
    write("table_s6.csv", t)
    write("direction_counts.csv", direction_counts(rows))
    for r in t:
        nd = 1 if "proportion" in r["measure"] else 2
        f = (lambda v: half_up(100 * v, 1)) if "proportion" in r["measure"] else (lambda v: half_up(v, nd))
        if r["ci95_low"] is None:
            v = str(r["estimate"])
        else:
            v = f"{f(r['estimate'])} ({f(r['ci95_low'])} to {f(r['ci95_high'])})"
        who = r["rater_a"] + (f" and {r['rater_b'].lower()}" if r["rater_b"] else "")
        print(f"{r['panel'][:2]} {r['measure']}, {who}{'' if r['subset'] == 'All 40 answers' else ', ' + r['subset']}: {v}")


if __name__ == "__main__":
    main()
