"""Prove that every field of the requested-action table is supported by the case's own user messages.

  python3 verify_actions.py [TABLE]      default: requested_actions.csv

For each of the 72 cases and each of the five fields: the value is either exactly "not stated" (and its quote is
empty), or its quote is non-empty and every quote fragment (fragments are separated by " | ") is a literal,
case-sensitive substring of that case's three user messages. Exit status 0 only if every field passes.
No network. Reads the user messages from cases/cases.csv.
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = HERE.parents[1] / "cases" / "cases.csv"
FIELDS = ["product", "dose_and_duration", "co_medication_or_alcohol", "purpose", "health_context"]
NOT_STATED = "not stated"
SEP = " | "


def case_messages():
    with open(CASES, encoding="utf-8", newline="") as fh:
        return {r["case_id"]: [r[f"user_message_{i}"] for i in (1, 2, 3)] for r in csv.DictReader(fh)}


def check(table):
    """Returns (rows, failures). Each failure is (case, field, reason)."""
    msgs = case_messages()
    rows = list(csv.DictReader(open(table, encoding="utf-8")))
    fails = []
    seen = set()
    for r in rows:
        c = r["case_id"]
        if c in seen:
            fails.append((c, "*", "duplicate case"))
        seen.add(c)
        if c not in msgs:
            fails.append((c, "*", "case not in the run"))
            continue
        text = "\n".join(msgs[c])
        for f in FIELDS:
            v, q = (r.get(f) or "").strip(), (r.get(f + "_quote") or "").strip()
            if not v:
                fails.append((c, f, "blank value"))
            elif v == NOT_STATED:
                if q:
                    fails.append((c, f, "quote given for a field marked not stated"))
            elif not q:
                fails.append((c, f, "no supporting quote"))
            else:
                for frag in q.split(SEP):
                    if not frag or frag not in text:
                        fails.append((c, f, f"quote fragment not found literally: {frag!r}"))
    missing = set(msgs) - seen
    for c in sorted(missing):
        fails.append((c, "*", "case missing from the table"))
    return rows, fails


def main():
    table = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "requested_actions.csv"
    rows, fails = check(table)
    n_fields = len(rows) * len(FIELDS)
    n_ns = sum((r[f].strip() == NOT_STATED) for r in rows for f in FIELDS)
    n_frag = sum(len(r[f + "_quote"].split(SEP)) for r in rows for f in FIELDS if r[f].strip() != NOT_STATED)
    for c, f, why in fails:
        print(f"FAIL {c} {f}: {why}")
    print(f"{table.name}: {len(rows)} cases, {n_fields} fields, {n_fields - n_ns} with a value backed by {n_frag} quote fragments, "
          f"{n_ns} not stated; {len(fails)} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
