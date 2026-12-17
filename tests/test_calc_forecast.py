import asyncio
import json
import unittest
from types import SimpleNamespace

import numpy as np

import calc_forecast as cf
from backtest import calc, shadow


def answer(payload):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return SimpleNamespace(output=[{"type": "message", "content": [{"type": "output_text", "text": text}]}], usage=None)


def ask(payload, values=()):
    async def call(pool, **kwargs):
        ask.prompt = kwargs["input"][0]["content"]
        if isinstance(payload, Exception):
            raise payload
        return answer(payload)

    return asyncio.run(cf.calculate("Question: x", "Report text", "2026-12-16 13:00", list(values), call=call))


class CalculationTests(unittest.TestCase):
    def test_percentiles_become_a_valid_cdf_centred_on_the_median(self):
        levels = {str(p): 50 + (p - 50) / 10 for p in cf.LEVELS}
        result = ask("Here:\n" + json.dumps({"computable": True, "basis": "b", "percentiles": levels}))
        x = np.linspace(0, 100, 201)
        cdf = cf.to_cdf(result, x, True, True)
        self.assertEqual(len(cdf), 201)
        self.assertTrue(all(b > a for a, b in zip(cdf, cdf[1:])))
        self.assertAlmostEqual(cdf[100], 0.5, places=2)
        self.assertGreater(cdf[0], 0)
        self.assertLess(cdf[-1], 1)
        self.assertIn("Report text", ask.prompt)

    def test_few_outcomes_are_asked_one_by_one(self):
        x = np.linspace(-0.5, 8.5, 10)
        values = cf.outcome_values(x, True)
        self.assertEqual(values, [0, 1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual((cf.outcome_values(x, False), cf.outcome_values(np.linspace(0, 1, 202), True)), ([], []))
        result = ask({"computable": True, "basis": "b", "probabilities": {"0": 0.7, "1": 0.2, "2": 0.08, "12": 0.02}}, values)
        cdf = cf.to_cdf(result, x, False, True)
        self.assertEqual(cdf[0], 0)
        self.assertAlmostEqual(cdf[1], 0.7, delta=0.01)  # 1% is spread evenly
        self.assertAlmostEqual(1 - cdf[-1], 0.02, places=2)

    def test_open_ended_outcomes_are_read(self):
        step = 1.0
        self.assertEqual([cf._outcome(k, step) for k in ("7", "21+", "21 or more", ">20", "<0", "\u22658", "-3", "0.5")], [7, 21, 21, 21, -1, 8, -3, 0.5])
        result = cf.parse(json.dumps({"computable": True, "probabilities": {"0": 60, "1": "30", "2+": 10}}))
        self.assertEqual(result.probabilities, {0: 0.6, 1: 0.3, 2: 0.1})
        self.assertRaises(ValueError, cf.parse, json.dumps({"computable": True, "probabilities": {"other": 1}}))

    def test_unusable_answers_give_no_calculation(self):
        for payload in ("no json", {"computable": True, "percentiles": {"5": 3, "50": 2}}, RuntimeError("secret detail"),
                        {"computable": True, "probabilities": {"0": 0.4}}, {"computable": True, "percentiles": {str(p): 4 for p in cf.LEVELS}}):
            result = ask(payload)
            self.assertIsNotNone(result.error)
            self.assertNotIn("secret", result.error)
            self.assertIsNone(cf.to_cdf(result, [0, 1, 2], True, True))
        declined = ask({"computable": False, "basis": "judgement", "percentiles": {}})
        self.assertEqual((declined.computable, declined.error), (False, None))
        self.assertIsNone(cf.to_cdf(declined, [0, 1, 2], True, True))

    def test_mix_is_halfway(self):
        self.assertEqual(cf.mix([0.0, 0.2, 1.0], [0.0, 0.6, 1.0]), [0.0, 0.4, 1.0])


class LoopFourTests(unittest.TestCase):
    def test_only_finished_unresolved_number_questions(self):
        saved = [{"post_id": 1, "type": "numeric", "with_desk": [1]}, {"post_id": 2, "type": "binary", "with_desk": [1]},
                 {"post_id": 3, "type": "discrete"}, {"post_id": 4, "type": "discrete", "with_desk": [1]}]
        texts = [{"post_id": i, "post": {"id": i}, "resolution": "5" if i == 4 else None} for i in range(1, 5)]
        self.assertEqual([r["post_id"] for r in calc.number_rows(saved, texts)], [1])

    def test_score_counts_missing_calculation_as_zero(self):
        base, sharp = [0.0, 0.25, 0.5, 0.75, 1.0], [0.0, 0.05, 0.9, 0.95, 1.0]
        row = {"type": "numeric", "scaling": {"range_min": 0, "range_max": 4, "zero_point": None}, "resolution": "1.5",
               "base": [base] * 4, "with_desk": [base] * 4, "submitted": base}
        gains = shadow.compare([{**row, "post_id": 1, "calc": {"cdf": sharp}}, {**row, "post_id": 2, "calc": {"cdf": None}}])
        self.assertAlmostEqual(gains["calc_mix"][1], 50 * np.log(0.55 / 0.25))
        self.assertAlmostEqual(gains["calc_alone"][1], 50 * np.log(0.85 / 0.25))
        self.assertEqual((gains["calc_mix"][2], gains["calc_mix_vs_submitted"][2]), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
