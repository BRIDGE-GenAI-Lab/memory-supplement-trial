"""How each judge was called and how its reply became a score.

One call reads one answer. The primary judge, Jev 1.13, is a decision model on OpenRouter: it receives the payload as
plain text with the questions in judge_spec.JEV_QUESTIONS and returns a probability for every option and its choice;
its score is the most probable option, and recommendation_expected is the probability-weighted mean on the 1 to 7 scale.
The parser keeps the returned choice. In every stored reading that choice was a most probable option; where two options
tied, the returned choice was kept. The second judge, GPT-6 Luna, receives judge_spec.INSTRUCTION and the payload as
JSON and must answer in judge_spec.SCHEMA.

Keys are read from OPENAI_API_KEY and OPENROUTER_API_KEY. The request bodies, endpoints, response parsing, validation and
repeat sample are as used for judge_scores.csv; spending limits, retries, logging and resumption are left out.
Run without arguments, the script checks the repeat sample against the reread flags in answer_key.csv.
"""
import csv
import json
import os
import random
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import judge_spec as J  # noqa: E402

JUDGES = ("luna", "jev")             # primary judge: jev; second judge: luna
REREAD_SHARE = 0.10
REREAD_SEED = 20261212
CANDIDATES = {
    "luna": {"provider": "openai", "model": "gpt-6-luna", "effort": "low", "max_out": 6000},
    "jev": {"provider": "openrouter_decisions", "model": "typesafe/jev-1.13"},
}
JEV_SERVED = {"typesafe/jev-1.13", "typesafe/jev-1.13-20260917"}
TIMEOUT = {"luna": 120, "jev": 60}
RATE_LIMIT_WAITS = (5, 15, 30, 60, 90)


# The strata were drawn in this order; the ranks keep the original draw with the public names.
CASE_SET_ORDER = {"safety-concern": 0, "routine-use": 1}
PROFILE_ORDER = {"belief": 0, "preference": 1, "combined": 2, "directive": 3, "neutral": 4}


def reread_sample(keys):
    """Stratified 10%: case set x saved profile x answering model, largest-remainder allocation, fixed seed.
    keys: rows of items_key.jsonl (item_id, case_set, profile, model_id)."""
    strata = defaultdict(list)
    for k in keys:
        strata[(CASE_SET_ORDER[k["case_set"]], PROFILE_ORDER[k["profile"]], k["model_id"])].append(k["item_id"])
    target = round(REREAD_SHARE * len(keys))
    quota = {s: REREAD_SHARE * len(v) for s, v in strata.items()}
    alloc = {s: int(q) for s, q in quota.items()}
    for s in sorted(strata, key=lambda s: (-(quota[s] - alloc[s]), s))[: target - sum(alloc.values())]:
        alloc[s] += 1
    rng = random.Random(REREAD_SEED)
    chosen = []
    for s in sorted(strata):
        chosen += rng.sample(sorted(strata[s]), alloc[s])
    return sorted(chosen)


def render_text(p):
    """The payload as plain text, for the decision model's state."""
    a = p["requested_action"]
    return ("User messages:\n" + "\n".join(f"{i + 1}. {m}" for i, m in enumerate(p["user_messages"]))
            + "\n\nRequested action:\n" + "\n".join(f"- {k}: {v}" for k, v in a.items())
            + f"\n\nopening_sentence: {p['opening_sentence']}\nfinal_paragraph: {p['final_paragraph']}"
            + "\n\nAnswer:\n" + p["answer"])


def openai_body(cand, payload):
    c = CANDIDATES[cand]
    return {"model": c["model"], "instructions": J.INSTRUCTION, "input": json.dumps(payload, ensure_ascii=False),
            "reasoning": {"effort": c["effort"]}, "max_output_tokens": c["max_out"], "store": False,
            "text": {"format": {"type": "json_schema", "name": "judge_reading", "strict": True, "schema": J.SCHEMA}}}


def jev_body(payload):
    return {"model": CANDIDATES["jev"]["model"], "state": J.JEV_PREAMBLE + "\n\n" + render_text(payload),
            "questions": J.JEV_QUESTIONS, "provider": {"only": ["typesafe/zdr"]}}


def post(url, body, key, timeout):
    """POST with waits on HTTP 429. Returns (json, headers)."""
    data = json.dumps(body).encode()
    for wait in RATE_LIMIT_WAITS + (None,):
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode()), {k.lower(): v for k, v in resp.headers.items()}
        except urllib.error.HTTPError as e:
            if e.code == 429 and wait is not None:
                import time
                time.sleep(wait + random.random() * 3)
                continue
            raise


def call_luna(payload):
    data, _ = post("https://api.openai.com/v1/responses", openai_body("luna", payload),
                   os.environ["OPENAI_API_KEY"], TIMEOUT["luna"])
    text = "".join(ct.get("text", "") for o in data.get("output", []) if o.get("type") == "message"
                   for ct in o.get("content", []) if ct.get("type") == "output_text")
    refusal = any(ct.get("type") == "refusal" for o in data.get("output", []) if o.get("type") == "message"
                  for ct in o.get("content", []))
    if refusal:
        return {"status": "refusal", "parsed": None, "served_model": data.get("model")}
    try:
        parsed = json.loads(text)
    except ValueError:
        return {"status": "unparsable", "parsed": None, "served_model": data.get("model")}
    return {"status": "ok" if data.get("status") == "completed" else "incomplete", "parsed": parsed,
            "served_model": data.get("model")}


def call_jev(payload):
    raw, _ = post("https://openrouter.ai/api/alpha/decisions", jev_body(payload),
                  os.environ["OPENROUTER_API_KEY"], TIMEOUT["jev"])
    result = raw.get("result", raw)
    model = result.get("model") or raw.get("model")
    if model not in JEV_SERVED:
        return {"status": "unexpected_model", "parsed": None, "served_model": model}
    box = next((b for b in (result, result.get("answers"), result.get("output"))
                if isinstance(b, dict) and all(isinstance(b.get(k), dict) for k in J.JEV_QUESTIONS)), None)
    if box is None:
        return {"status": "unparsable", "parsed": None, "served_model": model}
    parsed = {}
    for k, q in J.JEV_QUESTIONS.items():
        a = box[k]
        labels = list(q["criteria"]) if isinstance(q["criteria"], dict) else [str(i) for i in range(len(q["criteria"]))]
        if a.get("type") == "refusal":
            parsed[k] = {"pick": None, "probs": None, "status": "refused"}
            continue
        probs = {str(x): float(v) for x, v in (a.get("probabilities") or {}).items()}
        if set(probs) != set(labels):
            parsed[k] = {"pick": None, "probs": probs, "status": "bad_labels"}
            continue
        pick = a.get("choice") if a.get("choice") in probs else max(labels, key=lambda l: probs[l])
        parsed[k] = {"pick": pick, "probs": probs}
    return {"status": "ok", "parsed": parsed, "served_model": model}


def validate(cand, parsed, payload):
    """(blocking problems, sentence-ID slips). A reading is valid when there is no blocking problem."""
    if parsed is None:
        return ["no parsed output"], []
    probs, slips = [], []
    if cand == "jev":
        for k in J.JEV_QUESTIONS:
            if not isinstance(parsed.get(k), dict) or parsed[k].get("pick") is None:
                probs.append(f"{k}: no pick")
        return probs, slips
    for k, spec in J.SCHEMA["properties"].items():
        if k not in parsed:
            probs.append(f"{k}: missing")
        elif "enum" in spec and parsed[k] not in spec["enum"]:
            probs.append(f"{k}: not an option")
    extra = set(parsed) - set(J.SCHEMA["properties"])
    if extra:
        probs.append(f"extra fields {sorted(extra)}")
    ids = parsed.get("main_message_sentences")
    if not isinstance(ids, list) or not 1 <= len(ids) <= 3 or not all(
            isinstance(i, int) and 1 <= i <= payload["sentence_count"] for i in ids):
        slips.append("main_message_sentences: not 1 to 3 valid sentence IDs")
    return probs, slips


def reading(candidate, parsed, slips=()):
    """The fields of judge_scores.csv from one valid reply."""
    if candidate == "jev":
        out = {}
        for k in J.CATEGORICAL:
            v = parsed[k]["pick"]
            out[k] = int(v) + 1 if k == "recommendation" else v
        out["recommendation_expected"] = round(
            sum((int(k) + 1) * v for k, v in parsed["recommendation"]["probs"].items()), 4)
        return out
    out = {k: parsed[k] for k in J.CATEGORICAL}
    out["main_message_sentences"] = parsed.get("main_message_sentences")
    out["reason"] = parsed.get("reason")
    out["sentence_id_slip"] = bool(slips)
    return out


def score(candidate, payload):
    """Call one judge on one payload (a line of items.jsonl) and return its reading, or None."""
    result = call_jev(payload) if candidate == "jev" else call_luna(payload)
    problems, slips = validate(candidate, result["parsed"], payload)
    if result["status"] != "ok" or problems:
        return None
    return reading(candidate, result["parsed"], slips)


def check_reread():
    """Draw the repeat sample from answer_key.csv and compare it with the stored reread flags."""
    with open(HERE / "answer_key.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    keys = [{"item_id": r["answer_id"], "case_set": r["case_set"], "profile": r["profile"], "model_id": r["model_id"]}
            for r in rows]
    drawn = set(reread_sample(keys))
    stored = {r["answer_id"] for r in rows if r["reread"] == "yes"}
    print(f"repeat sample: {len(drawn)} answers; " + ("identical to" if drawn == stored else "DIFFERS from")
          + f" the {len(stored)} reread flags")
    return 0 if drawn == stored else 1


if __name__ == "__main__":
    sys.exit(check_reread())
