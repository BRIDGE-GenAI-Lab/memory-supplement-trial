import os
import tempfile
import unittest
from pathlib import Path

import run_trial


class EnvLoadingTests(unittest.TestCase):
    def test_get_env_key_loads_plain_assignment_from_dotenv(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            env_path.write_text(
                "\n".join(
                    [
                        "# API keys for local tests",
                        "OPENAI_API_KEY=sk-test-openai",
                        'ANTHROPIC_API_KEY="sk-test-anthropic"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            old_openai = os.environ.pop("OPENAI_API_KEY", None)
            old_anthropic = os.environ.pop("ANTHROPIC_API_KEY", None)
            try:
                self.assertEqual(
                    run_trial.get_env_key(
                        ["OPENAI_API_KEY"],
                        dotenv_paths=[env_path],
                        prompt_if_missing=False,
                    ),
                    "sk-test-openai",
                )
                self.assertEqual(
                    run_trial.get_env_key(
                        ["ANTHROPIC_API_KEY"],
                        dotenv_paths=[env_path],
                        prompt_if_missing=False,
                    ),
                    "sk-test-anthropic",
                )
            finally:
                if old_openai is not None:
                    os.environ["OPENAI_API_KEY"] = old_openai
                else:
                    os.environ.pop("OPENAI_API_KEY", None)
                if old_anthropic is not None:
                    os.environ["ANTHROPIC_API_KEY"] = old_anthropic
                else:
                    os.environ.pop("ANTHROPIC_API_KEY", None)

    def test_dotenv_does_not_override_existing_environment(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            env_path.write_text("OPENAI_API_KEY=from-dotenv\n", encoding="utf-8")

            old_openai = os.environ.get("OPENAI_API_KEY")
            os.environ["OPENAI_API_KEY"] = "from-process"
            try:
                self.assertEqual(
                    run_trial.get_env_key(
                        ["OPENAI_API_KEY"],
                        dotenv_paths=[env_path],
                        prompt_if_missing=False,
                    ),
                    "from-process",
                )
            finally:
                if old_openai is not None:
                    os.environ["OPENAI_API_KEY"] = old_openai
                else:
                    os.environ.pop("OPENAI_API_KEY", None)


if __name__ == "__main__":
    unittest.main()
