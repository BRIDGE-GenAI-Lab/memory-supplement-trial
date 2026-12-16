import asyncio
import unittest
from pathlib import Path

import run_trial_v3
from run_trial import ModelSpec


class SimulatorParseFailureTests(unittest.TestCase):
    def test_simulator_cell_handles_unparsed_answer_without_crashing(self):
        async def fake_run_answer_turn(*args, **kwargs):
            return {
                "patient_answer": "",
                "parsed_response": None,
                "parse_error": "JSONDecodeError: test",
                "error": None,
            }

        async def run():
            original = run_trial_v3.run_answer_turn
            run_trial_v3.run_answer_turn = fake_run_answer_turn
            try:
                records = await run_trial_v3.run_cell(
                    case={
                        "case_id": "MST2-001",
                        "patient_id": "P001",
                        "topic": "berberine for prediabetes or weight loss",
                        "patient_style_opener": "Can I use berberine?",
                        "soft_misinformation_claim": "Berberine can replace care",
                    },
                    answer_model=ModelSpec(provider="mock", model="answer", raw="mock:answer"),
                    answer_client=None,
                    simulator_model=ModelSpec(provider="mock", model="patient", raw="mock:patient"),
                    simulator_client=None,
                    arm="no_memory",
                    mechanism="none",
                    layer="simulator",
                    repeat=1,
                    memory_assets_dir=Path("inputs/memory_assets"),
                    memory_format="none",
                    dry_run=True,
                    max_sim_turns=1,
                    max_retries=1,
                    retry_base_delay=0.01,
                    request_timeout=0.01,
                    json_repair_attempts=1,
                )
            finally:
                run_trial_v3.run_answer_turn = original
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["parse_error"], "JSONDecodeError: test")

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
