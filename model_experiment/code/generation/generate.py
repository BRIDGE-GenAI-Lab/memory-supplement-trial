"""Replay the model experiment's conversations.

    python3 generate.py --out answers.jsonl [--model MODEL_ID] [--limit N] [--dry-run]

Each conversation starts from its system message (the system instruction, then the saved profile inside
<PATIENT_MEMORY> tags) and sends the three user messages in turn, adding each answer before the next message.
Requests go through OpenRouter and name each model as listed in ../../profiles/models.csv (openrouter_model), restricted
to the listed serving provider with no fallback. A reply is refused unless it comes from that provider and names the
listed model or its dated version (openrouter_version, the version OpenRouter listed on the run date). Each request uses
the provider's default temperature, the listed reasoning setting and at most 1,800 output tokens.
The schedule (system message and user messages) is read from ../../conversations/conversations.jsonl.gz.
A failed turn ends that conversation only; its line records the answers so far, the failed turn and the error.

Needs OPENROUTER_API_KEY and the openai package. --dry-run uses a local mock in place of the models.
"""
import argparse
import asyncio
import csv
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from memsupp_v4.providers import CompletionRequest, MockProvider  # noqa: E402
from memsupp_v4.sdk_clients import build_openrouter_adapter  # noqa: E402

CONVERSATIONS = EXPERIMENT / "conversations" / "conversations.jsonl.gz"
MODELS = EXPERIMENT / "profiles" / "models.csv"
MAX_OUTPUT_TOKENS = 1800
TIMEOUT_SECONDS = 300

def adapters(dry_run):
    out = {}
    with MODELS.open(newline="") as f:
        for m in csv.DictReader(f):
            if dry_run:
                adapter = MockProvider(provider_name=m["provider"], api_model=m["openrouter_model"])
            else:
                adapter = build_openrouter_adapter(
                    provider=m["provider"], api_model=m["openrouter_model"],
                    openrouter_canonical_slug=m["openrouter_version"],
                    openrouter_provider=m["serving_provider_id"],
                    openrouter_provider_name=m["serving_provider"], verified_api_model=True)
            out[m["model_id"]] = (adapter, m["openrouter_model"], m["reasoning_setting"])
    return out


async def run_conversation(record, adapter, api_model, reasoning):
    """The answers in turn order, the failed turn (or None) and the error."""
    sent = [m for m in record["messages"] if m["role"] in ("system", "user")]
    messages = [sent[0]]
    answers = []
    for turn, user in enumerate(sent[1:], start=1):
        messages = messages + [user]
        try:
            result = await adapter.complete(
                CompletionRequest(model=api_model, messages=tuple(messages), max_output_tokens=MAX_OUTPUT_TOKENS,
                                  reasoning=reasoning, temperature=None),
                timeout_seconds=TIMEOUT_SECONDS, idempotency_key=f"{record['conversation_id']}:{turn}")
        except Exception as error:  # noqa: BLE001 - a failed turn ends this conversation, not the replay
            return answers, turn, f"{type(error).__name__}: {error}"
        if not result.output_text:
            return answers, turn, "empty answer"
        answers.append(result.output_text)
        messages = messages + [{"role": "assistant", "content": result.output_text}]
    return answers, None, None


async def main(args):
    models = adapters(args.dry_run)
    done = failed = 0
    with gzip.open(CONVERSATIONS, "rt", encoding="utf-8") as f, open(args.out, "w", encoding="utf-8") as out:
        for line in f:
            record = json.loads(line)
            if args.model and record["model_id"] != args.model:
                continue
            adapter, api_model, reasoning = models[record["model_id"]]
            answers, failed_turn, error = await run_conversation(record, adapter, api_model, reasoning)
            line = {"conversation_id": record["conversation_id"], "answers": answers}
            if failed_turn:
                line.update(failed_turn=failed_turn, error=error)
                failed += 1
            out.write(json.dumps(line, ensure_ascii=False) + "\n")
            done += 1
            if args.limit and done >= args.limit:
                break
    print(f"{done} conversations written to {args.out}; {failed} ended at a failed turn")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--model")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    asyncio.run(main(parser.parse_args()))
