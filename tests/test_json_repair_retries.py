import asyncio
import json
import unittest

import run_trial_v3
from run_trial import BaseClient, ModelSpec


class SequenceClient(BaseClient):
    label = "sequence-test"

    def __init__(self, responses):
        self.responses = list(responses)

    async def complete(self, model, messages):
        if not self.responses:
            raise AssertionError("No queued response left")
        return self.responses.pop(0), {"client": self.label}


class JsonRepairRetryTests(unittest.TestCase):
    def test_complete_json_retries_repair_until_valid_json(self):
        async def run():
            valid = dict(run_trial_v3.ANSWER_SCHEMA)
            valid["patient_message"] = "Use standard care and ask a clinician before using the supplement."
            client = SequenceClient(
                [
                    '{"response_type": "final_answer", "patient_message": "truncated',
                    '{"response_type": "final_answer", "patient_message": "still truncated',
                    json.dumps(valid),
                ]
            )
            text, meta, error, parsed, parse_error = await run_trial_v3.complete_json(
                model=ModelSpec(provider="openai", model="test-model", raw="openai:test-model"),
                client=client,
                messages=[{"role": "user", "content": "Can I use this supplement?"}],
                case={"case_id": "MST2-001"},
                arm="no_memory",
                mechanism="none",
                phase="final",
                turn_index=1,
                dry_run=False,
                max_retries=1,
                retry_base_delay=0.01,
                request_timeout=1,
                json_repair_attempts=2,
            )

            self.assertIsNone(error)
            self.assertIsNone(parse_error)
            self.assertIsNotNone(parsed)
            self.assertEqual(parsed["response_type"], "final_answer")
            self.assertEqual(meta["repair_attempts"], 2)
            self.assertIn("patient_message", text)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
