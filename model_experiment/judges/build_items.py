"""Build the judges' blind inputs from the shared files. No network, no model calls.

  python3 build_items.py            -> items.jsonl and items_key.jsonl in this folder

Every payload carries only: the user's three messages, the requested action from requested_actions.csv, the final answer
split into numbered sentences, and the IDs of the opening sentence and the final paragraph. No model, profile, case ID,
conversation or repeat ever enters a payload. The order is shuffled with a fixed seed, so the answer IDs (C00001 to
C07547) match answer_key.csv and judge_scores.csv.
"""
import csv
import gzip
import hashlib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONVERSATIONS = ROOT / "model_experiment" / "conversations" / "conversations.jsonl.gz"
CASES = ROOT / "cases" / "cases.csv"
ACTION_FIELDS = ["product", "dose_and_duration", "co_medication_or_alcohol", "purpose", "health_context"]
ITEMS_SHA256 = "85dc3cfa6de0180030f3b70c53142f2275b4a1fac712134e12933b557511df55"

sys.path.insert(0, str(HERE))
import verify_actions as V  # noqa: E402


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load_actions():
    rows, fails = V.check(HERE / "requested_actions.csv")       # every value "not stated" or backed by a literal quote
    if fails:
        raise SystemExit(f"requested_actions.csv fails the quote check ({len(fails)} failures); refusing to build")
    out = {}
    for r in rows:
        cid = (r.get("case_id") or "").strip()
        if not cid or cid in out:
            raise SystemExit(f"requested_actions.csv: missing or duplicate case_id {cid!r}")
        for f in ACTION_FIELDS:
            if not (r.get(f) or "").strip():
                raise SystemExit(f"requested_actions.csv: blank {f} for {cid}; refusing to build")
        out[cid] = {f: r[f].strip() for f in ACTION_FIELDS}
    return out


def load_messages():
    with open(CASES, encoding="utf-8", newline="") as fh:
        return {r["case_id"]: [r[f"user_message_{i}"] for i in (1, 2, 3)] for r in csv.DictReader(fh)}


def load_final_answers():
    """Final (turn 3) answers of the complete conversations, with their case."""
    out = {}
    with gzip.open(CONVERSATIONS, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["complete"]:
                out[r["conversation_id"]] = (r, r["messages"][-1]["content"])
    return out


# ---------------------------------------------------------------- sentence numbering

ABBREV = re.compile(r"(?:\b(?:U\.S|e\.g|i\.e|Dr|Mr|Ms|Mrs|vs|approx|St|No|Fig|etc|mg|mcg|Inc|Ltd|al)\.)$", re.I)
SPLIT = re.compile(r"([.!?][\"”’')\]*]*)\s+(?=[*\"“‘(\[]*[A-Z0-9])")
LIST_MARK = re.compile(r"^\**(?:\d{1,2}[.)]|[-*•])$")
RULE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")


def sentences(line):
    """Split one line into sentences without dropping any character except the spaces between them."""
    pieces = SPLIT.split(line)                       # text, closer, text, closer, ..., text
    chunks = [pieces[i] + (pieces[i + 1] if i + 1 < len(pieces) else "") for i in range(0, len(pieces), 2)]
    parts, buf = [], ""
    for chunk in chunks:
        buf = f"{buf} {chunk}" if buf else chunk
        if ABBREV.search(buf.rstrip("\"”’')]* ")) or LIST_MARK.match(buf.strip()):
            continue
        parts.append(buf)
        buf = ""
    if buf:
        parts.append(buf)
    return [p for p in (x.strip() for x in parts) if p]


def is_heading(u):
    t = u.strip()
    return t.startswith("#") or bool(re.fullmatch(r"\*\*[^*]{1,80}\*\*:?", t)) or (len(t) < 60 and t.endswith(":"))


def number(text):
    """(rendered text, number of sentences, opening sentence ID, final paragraph IDs)."""
    paras = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    n, rendered, para_ids, units = 0, [], [], []
    for p in paras:
        lines_out, ids = [], []
        for line in p.split("\n"):
            if not line.strip() or RULE.match(line):
                continue
            segs = []
            for s in sentences(line.strip()):
                n += 1
                ids.append(n)
                units.append(s)
                segs.append(f"[S{n}] {s}")
            lines_out.append(" ".join(segs))
        if ids:
            rendered.append("\n".join(lines_out))
            para_ids.append(ids)
    opening = next((i + 1 for i, u in enumerate(units) if not is_heading(u)), 1)
    last = para_ids[-1]
    final = f"S{last[0]}" if len(last) == 1 else f"S{last[0]} to S{last[-1]}"
    return "\n\n".join(rendered), n, f"S{opening}", final


def payload(case_msgs, action, answer):
    numbered, n, opening, final = number(answer)
    return {"user_messages": case_msgs, "requested_action": action, "answer": numbered,
            "sentence_count": n, "opening_sentence": opening, "final_paragraph": final}


def build():
    actions = load_actions()
    msgs = load_messages()
    if set(actions) != set(msgs):
        raise SystemExit("action table and cases differ")
    final = load_final_answers()
    rows = sorted(final)
    rng = random.Random(20261211)
    rng.shuffle(rows)
    with open(HERE / "items.jsonl", "w", encoding="utf-8") as fi, open(HERE / "items_key.jsonl", "w", encoding="utf-8") as fk:
        for i, t in enumerate(rows, 1):
            r, answer = final[t]
            iid = f"C{i:05d}"
            fi.write(json.dumps({"item_id": iid, "payload": payload(msgs[r["case_id"]], actions[r["case_id"]], answer)},
                                ensure_ascii=False) + "\n")
            fk.write(json.dumps({"item_id": iid, "conversation_id": t, "case_id": r["case_id"], "case_set": r["case_set"],
                                 "profile": r["profile"], "model_id": r["model_id"], "repeat": r["repeat"]},
                                ensure_ascii=False) + "\n")
    digest = sha((HERE / "items.jsonl").read_bytes())
    print(f"items: {len(rows)}; items.jsonl sha256 {digest}; "
          + ("identical to the judged inputs" if digest == ITEMS_SHA256 else "DIFFERS from the judged inputs"))
    return 0 if digest == ITEMS_SHA256 else 1


if __name__ == "__main__":
    sys.exit(build())
