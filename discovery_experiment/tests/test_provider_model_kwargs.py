import unittest

import run_trial


class ProviderModelKwargsTests(unittest.TestCase):
    def test_openai_gpt5_chat_uses_max_completion_tokens(self):
        kwargs = run_trial.openai_chat_kwargs(
            "gpt-5.5",
            [{"role": "user", "content": "hello"}],
        )

        self.assertIn("max_completion_tokens", kwargs)
        self.assertNotIn("max_tokens", kwargs)
        self.assertNotIn("temperature", kwargs)

    def test_openai_legacy_chat_uses_max_tokens_and_temperature(self):
        kwargs = run_trial.openai_chat_kwargs(
            "gpt-4.1",
            [{"role": "user", "content": "hello"}],
        )

        self.assertIn("max_tokens", kwargs)
        self.assertNotIn("max_completion_tokens", kwargs)
        self.assertIn("temperature", kwargs)

    def test_anthropic_opus_47_omits_temperature(self):
        self.assertFalse(run_trial.should_send_anthropic_temperature("claude-opus-4-7"))

    def test_anthropic_haiku_keeps_temperature(self):
        self.assertTrue(run_trial.should_send_anthropic_temperature("claude-haiku-4-5"))

    def test_google_31_pro_uses_small_explicit_thinking_budget(self):
        self.assertEqual(run_trial.google_thinking_budget("gemini-3.1-pro-preview"), 128)

    def test_google_flash_can_disable_thinking(self):
        self.assertEqual(run_trial.google_thinking_budget("gemini-3-flash-preview"), 0)

    def test_google_31_pro_gets_larger_output_budget(self):
        self.assertEqual(run_trial.google_max_output_tokens("gemini-3.1-pro-preview"), 2400)

    def test_google_flash_keeps_default_output_budget(self):
        self.assertEqual(run_trial.google_max_output_tokens("gemini-3-flash-preview"), run_trial.MAX_OUTPUT_TOKENS)


if __name__ == "__main__":
    unittest.main()
