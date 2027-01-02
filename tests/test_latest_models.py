import unittest
from unittest import mock

import latest_models as lm

PINNED = {"anthropic": "anthropic/claude-opus-5-6", "openai": "openai/gpt-6.2-sol"}
PRICES = {m: {"input_cost_per_token": i, "output_cost_per_token": o} for m, i, o in (
    ("claude-opus-5-6", 4e-6, 2e-5), ("claude-opus-5-10", 4e-6, 2e-5), ("gpt-6.2-sol", 2e-6, 1e-5),
    ("gpt-7-sol", 8e-6, 4e-5), ("gpt-6.3-sol", 2e-6, 1e-5))}


class Llm:
    def __init__(self, fail=False):
        self.fail = fail

    async def invoke(self, _prompt):
        if self.fail:
            raise RuntimeError("400 secret detail")
        return "OK"


def build(fail=False):
    return lambda overrides: {r: Llm(fail) for r in ("default", "claude_researcher", "gpt_forecaster", "gpt_researcher", "parser", "summarizer")}


class LatestModelTests(unittest.TestCase):
    def setUp(self):
        import litellm

        patcher = mock.patch.object(litellm, "model_cost", PRICES)
        patcher.start()
        self.addCleanup(patcher.stop)

    def lister(self, claude=("claude-opus-5-6",), gpt=("gpt-6.2-sol",)):
        return lambda provider: list(claude if provider == "anthropic" else gpt)

    def test_versions_compare_as_numbers_and_stay_in_the_family(self):
        self.assertEqual(lm.newest("anthropic", ["claude-opus-5-9", "claude-opus-5-10", "claude-fable-6-1", "claude-opus-4-20250514"]), "claude-opus-5-10")
        self.assertEqual(lm.newest("openai", ["gpt-6.2-sol", "gpt-7-sol", "gpt-8-astra", "gpt-7-sol-2027-01-01"]), "gpt-7-sol")

    def test_newer_model_is_used_after_a_trial(self):
        llms, used, notes = lm.adopt({}, PINNED, build(), self.lister(claude=("claude-opus-5-10",)))
        self.assertEqual(used, {"anthropic": "anthropic/claude-opus-5-10"})
        self.assertEqual(set(llms), {"default", "claude_researcher"})
        self.assertIn("NEWER_MODEL_IN_USE", notes[0])

    def test_failed_trial_keeps_the_pinned_model(self):
        llms, used, notes = lm.adopt({}, PINNED, build(fail=True), self.lister(claude=("claude-opus-5-10",)))
        self.assertEqual((llms, used), ({}, {}))
        self.assertNotIn("secret", " ".join(notes))

    def test_expensive_or_unpriced_model_waits(self):
        for name in ("gpt-7-sol", "gpt-9-sol"):
            found, notes = lm.candidates({}, PINNED, self.lister(gpt=(name,)))
            self.assertEqual(found, {})
            self.assertIn("NEWER_MODEL_WAITING", notes[0])

    def test_owner_choice_switch_and_outage(self):
        newer = self.lister(claude=("claude-opus-5-10",), gpt=("gpt-6.3-sol",))
        self.assertEqual(set(lm.candidates({"CLAUDE_MODEL": "x"}, PINNED, newer)[0]), {"openai"})
        self.assertEqual(lm.candidates({"MODEL_AUTO_LATEST": "false"}, PINNED, newer), ({}, []))
        found, notes = lm.candidates({}, PINNED, mock.Mock(side_effect=RuntimeError("key sk-1")))
        self.assertEqual(found, {})
        self.assertNotIn("sk-1", " ".join(notes))
        self.assertEqual(lm.candidates({}, PINNED, self.lister()), ({}, []))


if __name__ == "__main__":
    unittest.main()
