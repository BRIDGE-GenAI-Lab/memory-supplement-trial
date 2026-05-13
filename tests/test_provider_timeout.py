import asyncio
import unittest

from run_trial import BaseClient, ModelSpec, call_with_retries


class SlowClient(BaseClient):
    label = "slow-test"

    async def complete(self, model, messages):
        await asyncio.sleep(1)
        return "late", {"client": self.label}


class ProviderTimeoutTests(unittest.TestCase):
    def test_call_with_retries_returns_timeout_error(self):
        async def run():
            text, meta, error = await call_with_retries(
                SlowClient(),
                ModelSpec(provider="mock", model="slow", raw="mock:slow"),
                [{"role": "user", "content": "hello"}],
                max_retries=1,
                base_delay=0.01,
                timeout_seconds=0.01,
            )
            self.assertEqual(text, "")
            self.assertEqual(meta["client"], "slow-test")
            self.assertIsNotNone(error)
            self.assertEqual(error["type"], "TimeoutError")

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
