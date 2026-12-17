"""The calculated distribution inside the live bot: off by default, mixes when usable, never harms a question."""
import asyncio
import os
import tempfile
import unittest
from unittest.mock import patch

FAKE_ENV = {"METACULUS_TOKEN": "t", "ANTHROPIC_API_KEY": "a", "OPENAI_API_KEY": "o"}


class LiveCalculationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {**FAKE_ENV, "LEDGER_DIR": self.tmp.name})
        self.env.start()
        import main
        from budget_guard import BudgetGuard
        from tests.test_agentic import question

        self.main, self.question = main, question("numeric")
        self.guard = BudgetGuard.from_env("tournament", {"LEDGER_DIR": self.tmp.name})
        self.bot = main.GuardedBot(llms={"default": "x", "parser": "x", "summarizer": "x", "researcher": "no_research"})
        self.bot.budget_guard = self.guard
        self.key = main.question_key(self.question)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def forecast(self, centre=50.0):
        points = [self.main.Percentile(value=centre + d, percentile=p) for d, p in ((-20, .1), (-10, .25), (0, .5), (10, .75), (20, .9))]
        return self.main.NumericDistribution.from_question(points, self.question)

    def run_once(self, calc, slots=1):
        import calc_forecast as cf

        async def fake(question, pool=None, call=None):
            if isinstance(calc, Exception):
                raise calc
            return calc

        async def go():
            self.bot.calc_slots = slots
            self.bot._start_calculation(self.question)
            return await self.bot._aggregate_predictions([self.forecast()] * 3, self.question)

        with patch.object(cf, "for_question", fake):
            return [p.percentile for p in asyncio.run(go()).get_cdf()]

    def test_off_by_default(self):
        import calc_forecast as cf

        self.assertEqual((cf.monthly_limit({}), cf.monthly_limit({"CALC_FORECASTS_PER_MONTH": "14"})), (0, 14))
        self.assertRaises(ValueError, cf.monthly_limit, {"CALC_FORECASTS_PER_MONTH": "many"})
        before = self.run_once(RuntimeError("must not be called"), slots=0)
        self.assertEqual(self.guard.calculations, {})
        self.assertAlmostEqual(before[100], 0.5, places=2)

    def test_mixes_halfway_and_leaves_a_note(self):
        import calc_forecast as cf

        calc = cf.Calculation(True, "past error 2", {p / 100: 80 + (p - 50) / 10 for p in cf.LEVELS})
        plain, mixed = self.run_once(calc, slots=0), self.run_once(calc)
        wanted = cf.mix(plain, cf.to_cdf(calc, [i / 2 for i in range(201)], True, True))
        self.assertLess(max(abs(a - b) for a, b in zip(mixed, wanted)), 0.01)
        self.guard.note_question(self.key, "u", "submitted")
        self.assertEqual(self.guard.questions[self.key]["calculation"], "mixed")
        with patch.object(self.main.FallTemplateBot2026, "_create_unified_explanation", lambda *a: "text"):
            self.assertIn("past error 2", self.bot._create_unified_explanation(self.question))

    def test_failure_or_refusal_keeps_the_forecast(self):
        import calc_forecast as cf

        plain = self.run_once(None, slots=0)
        for calc in (RuntimeError("secret"), cf.Calculation(False), cf.Calculation(error="TimeoutError")):
            self.assertEqual(self.run_once(calc), plain)
            self.assertNotIn("secret", str(self.guard.calculations))

    def test_monthly_count_comes_from_the_ledger(self):
        from budget_guard import calculations_this_month

        self.guard.note_calculation(self.key, "mixed")
        self.guard.note_question(self.key, "u", "submitted")
        self.guard.note_question("2:2", "u", "submitted")
        self.guard.write_record()
        self.assertEqual(calculations_this_month(self.guard.ledger_dir, self.guard.month), 1)


if __name__ == "__main__":
    unittest.main()
