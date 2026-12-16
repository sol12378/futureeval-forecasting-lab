import math
import unittest

import numpy as np

import series_model as sm
from backtest import numeric, series_data


def question(**extra):
    rng = np.random.default_rng(0)
    values = 100 + np.cumsum(rng.normal(0, 1, 200))
    return {"id": "a@1+3", "series": "a", "name": "thing", "unit": "points", "family": "f", "type": "numeric", "asked": "2026-07-10",
            "resolves": "2026-07-15", "ahead": 3, "history": [["2026-01-01", float(v)] for v in values], "resolution": float(values[-1] + 0.5), "step": 0.01,
            "scaling": {"range_min": float(values[-1] - 15), "range_max": float(values[-1] + 15), "zero_point": None}, "cdf_size": 201,
            "open_lower_bound": True, "open_upper_bound": True, "split": "cv"} | extra


class SeriesModelTests(unittest.TestCase):
    def test_smooth_cdf_passes_through_the_percentiles_and_has_thin_tails(self):
        x = np.linspace(0, 200, 201)
        cdf = sm.smooth_cdf({0.1: 80, 0.5: 100, 0.9: 120}, x)
        self.assertAlmostEqual(cdf[80], 0.1, places=3)
        self.assertAlmostEqual(cdf[100], 0.5, places=3)
        self.assertLess(cdf[40], 0.001)
        self.assertTrue((np.diff(cdf) >= 0).all())

    def test_width_stretches_around_the_median(self):
        x = np.linspace(0, 200, 201)
        wide = sm.smooth_cdf({0.1: 80, 0.5: 100, 0.9: 120}, x, 2.0)
        self.assertAlmostEqual(wide[60], 0.1, places=3)
        self.assertAlmostEqual(wide[100], 0.5, places=3)

    def test_finished_cdf_is_acceptable_to_metaculus(self):
        for low in (True, False):
            for raw in (np.linspace(0, 1, 201), np.zeros(201), np.ones(201), np.r_[np.zeros(100), np.ones(101)]):
                cdf = sm.finish(raw, low, True)
                self.assertGreaterEqual(np.diff(cdf).min(), 0.01 / 200 * 0.9)
                self.assertTrue(0 <= cdf[0] and cdf[-1] <= 1)
                self.assertEqual(cdf[0] == 0, not low)

    def test_history_forecast_is_centred_and_covers_about_the_right_share(self):
        q = question()
        x = np.linspace(50, 150, 1001)
        cdf = sm.history_cdf([v for _, v in q["history"]], 3, x, 0.01)
        last = q["history"][-1][1]
        self.assertAlmostEqual(float(np.interp(0.5, cdf, x)), last, delta=1.0)
        self.assertAlmostEqual(float(np.interp(0.9, cdf, x) - np.interp(0.1, cdf, x)), 2 * 1.2816 * math.sqrt(3), delta=1.6)


class NumericTests(unittest.TestCase):
    def test_parse_accepts_money_and_rejects_disorder(self):
        self.assertEqual(numeric.parse("\n".join(f"**Percentile {p}:** $1,{p}0.5" for p in (10, 20, 40, 60, 80)))["10"], 1100.5)
        self.assertIsNone(numeric.parse("\n".join(f"Percentile {p}: {100 - p}" for p in (10, 20, 40, 60, 80))))
        self.assertEqual(numeric.parse("\n".join(f"Percentile {p}: -{100 - p}" for p in (10, 20, 40, 60, 80)))["10"], -90)

    def test_prompt_hides_the_answer_and_uses_plain_numbers(self):
        q = question(resolution=7654321.0)
        for arm in ("live", "stats"):
            text = numeric.prompt(q, arm)
            self.assertNotIn("7654321", text.replace(",", ""))
            self.assertNotIn("e+0", text)
        self.assertEqual(numeric.show(1932000.0), "1,932,000")
        self.assertEqual(numeric.show(0.0123), "0.0123")

    def test_library_shape_scores_and_learned_width_fixes_an_overwide_model(self):
        rng = np.random.default_rng(1)
        rows, answers = [], {}
        for i in range(80):
            q = question(id=f"q{i}", series=f"s{i % 10}", resolution=0.0)
            q["resolution"] = q["history"][-1][1] + float(rng.normal(0, 1))
            rows.append(q)
            answers[q["id"]] = {"m:live": {str(p): q["history"][-1][1] + 2.0 * sm.NORMAL.inv_cdf(p / 100) for p in (10, 20, 40, 60, 80, 90)}}
        data = numeric.Data(rows, answers, ["m"])
        self.assertFalse(math.isnan(data.points(0, numeric.BASELINE, {"m": 1.0}, 0.0)))
        widths, _ = numeric.fit(data, numeric.Config(shape="smooth", width="fit"), list(range(80)))
        self.assertLess(widths["m"], 0.75)

    def test_questions_never_mix_splits(self):
        points = [(str(series_data.date(2025, 10, 1) + series_data.timedelta(days=i)), 50 + math.sin(i)) for i in range(437)]
        rows = series_data.questions([{"id": "s", "name": "n", "unit": "u", "family": "f", "step": 0.001, "count": False, "points": points}])
        self.assertEqual(len(rows), 8)
        for q in rows:
            self.assertLess(q["history"][-1][0], q["resolves"])
            self.assertTrue(q["resolves"] <= "2026-09-30" if q["split"] == "cv" else q["asked"] >= "2026-10-02")
