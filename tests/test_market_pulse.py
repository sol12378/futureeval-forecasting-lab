import asyncio
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest import mock

import numpy as np

import market_history as mh
import seasons
import team_budget

NOW = datetime(2027, 1, 10, 22, 30, tzinfo=timezone.utc)
CLOSE = datetime(2027, 1, 11, 4, tzinfo=timezone.utc)
RESOLVE = datetime(2027, 1, 22, 21, tzinfo=timezone.utc)
SPREAD = ("Each subquestion will resolve as the difference between the percent stock price return of "
          "[Nasdaq](https://finance.yahoo.com/quote/NQ%3DF/history/) and that of [S&P](https://finance.yahoo.com/quote/ES%3DF/history/)")
LEVEL = "the last available daily value published on the [FRED website](https://fred.stlouisfed.org/series/DGS10) for the final calendar day"


class EntryTests(unittest.TestCase):
    def test_running_quarter_is_found(self):
        listing = [{"id": 9, "slug": "market-pulse-27q1", "start_date": "2027-01-03T12:00:00Z", "close_date": "2027-04-01T12:00:00Z"},
                   {"id": 8, "slug": "market-pulse-26q4", "start_date": "2026-10-04T12:00:00Z", "close_date": "2026-12-31T12:00:00Z"},
                   {"id": 7, "slug": "spring-futureeval-2027", "start_date": "2027-01-01", "close_date": "2027-05-01"}]
        with mock.patch.object(seasons, "_projects", return_value=listing):
            self.assertEqual(seasons.market_pulse(None, NOW)[0], [9])
            self.assertEqual(seasons.market_pulse(None, datetime(2027, 1, 2, tzinfo=timezone.utc))[0], [])
        with mock.patch.object(seasons, "_projects", side_effect=RuntimeError("token")):
            ids, note = seasons.market_pulse(None, NOW)
        self.assertEqual(ids, [])
        self.assertNotIn("token", note)

    def test_only_the_last_hours_are_due(self):
        for hours, expected in ((5.5, True), (7, False), (-1, False)):
            self.assertIs(seasons.due(SimpleNamespace(close_time=NOW + timedelta(hours=hours)), NOW), expected)

    def test_audit_flags_unforecast_deadlines_only(self):
        import main

        def q(hours, done, name):
            return SimpleNamespace(close_time=NOW + timedelta(hours=hours), open_time=NOW - timedelta(days=5), already_forecasted=done, page_url=name)

        found = main.find_missed_pulse([q(1, False, "soon"), q(5, False, "later"), q(-3, False, "gone"), q(-3, True, "done"), q(-40, False, "old")], NOW, 24)
        self.assertEqual(found, ["soon", "gone"])

    def run_live(self, acx=(), **env):
        """The whole tournament run with a fake Metaculus and no model calls."""
        import os
        import tempfile

        import main

        now, done, self.teams = datetime.now(timezone.utc), [], {}

        def q(post, hours):
            return SimpleNamespace(id_of_post=post, id_of_question=post, page_url=f"https://m/{post}", already_forecasted=False,
                                   close_time=now + timedelta(hours=hours), open_time=now - timedelta(hours=1))

        boards = {33121: [q(1, 2)], "minibench": [q(2, 2)], 9: [q(3, 3), q(4, 100)], 7: [q(5, 8000)]}

        class Client:
            CURRENT_AI_COMPETITION_ID, CURRENT_MINIBENCH_ID = 33121, "minibench"

            def get_all_open_questions_from_tournament(self, tournament):
                return boards[tournament]

        async def forecast(bot, questions, return_exceptions):
            for question in questions:
                question.already_forecasted = True
                done.append((question.id_of_post, "market_history" in bot.research_sources, bot.extra_claude_passes))
                self.teams[question.id_of_post] = (bot.stage, len(bot.team_arms), len(bot.forecaster_plan))
            return []

        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {
                "METACULUS_TOKEN": "t", "ANTHROPIC_API_KEY": "a", "OPENAI_API_KEY": "o", "LEDGER_DIR": folder,  # gitleaks:allow
                "ENABLE_LIVE_FORECASTS": "true", "CLAUDE_EXTRA_PASSES": "2", **env}), \
                mock.patch.object(main, "MetaculusClient", Client), \
                mock.patch.object(main.seasons, "running", return_value=([33121], "season", False)), \
                mock.patch.object(main.seasons, "market_pulse", return_value=([9], "pulse")), \
                mock.patch.object(main.seasons, "acx", return_value=(acx, "acx")), \
                mock.patch.object(main.latest_models, "adopt", return_value=({}, {"anthropic": "anthropic/claude-opus-9-9"}, [])), \
                mock.patch.object(main, "unpriced_models", return_value=[]), \
                mock.patch.object(main, "_probe_providers", return_value=False), \
                mock.patch.object(main.seasons, "windows", return_value=[]), \
                mock.patch.object(main.GuardedBot, "forecast_questions", forecast):
            code = main.run("tournament")
        return code, done

    def test_live_run_gives_market_pulse_a_cheap_first_and_a_full_last_forecast(self):
        code, done = self.run_live()
        self.assertEqual(code, 0)
        self.assertEqual(done, [(1, False, 2), (3, True, 0), (4, True, 0), (2, False, 2)])  # MiniBench comes last
        self.assertEqual(self.teams[3], ("final", 8, 8))  # three questions, a whole budget: the largest team
        self.assertEqual(self.teams[4], ("initial", 0, 2))

    def test_each_tournament_has_its_switch(self):
        self.assertEqual([d[0] for d in self.run_live(MINIBENCH_ENABLED="false")[1]], [1, 3, 4])
        self.assertEqual([d[0] for d in self.run_live(MARKET_PULSE_ENABLED="false")[1]], [1, 2])

    def test_acx_contest_is_forecast_in_full_before_minibench(self):
        code, done = self.run_live(acx=[7])
        self.assertEqual((code, [d[0] for d in done]), (0, [1, 5, 3, 4, 2]))
        self.assertEqual(self.teams[5][1:], (8, 8))

    def test_minibench_is_skipped_when_the_money_is_needed_elsewhere(self):
        with mock.patch.object(team_budget, "split", lambda left, main, mini, costs: (team_budget.fixed(0, 0, costs), None)):
            self.assertEqual([d[0] for d in self.run_live()[1]], [1, 3, 4])


class CalculationTests(unittest.TestCase):
    def test_question_shapes(self):
        self.assertEqual(mh.plan("How much will NQ exceed ES?", SPREAD), ("difference", ("NQ=F", "ES=F")))
        self.assertEqual(mh.plan("What will the 10-year yield be?", LEVEL), ("level", ("DGS10",)))
        self.assertEqual(mh.plan("What will be the maximum intraday value of the VIX?", "highest HIGH value"), ("maximum", ("^VIX",)))
        self.assertIsNone(mh.plan("What will Apple's revenue be?", "https://finance.yahoo.com/quote/AAPL/"))

    def test_period_is_ten_trading_days(self):
        self.assertEqual(mh.trading_days(CLOSE, RESOLVE), 10)

    def test_simulation_recovers_the_width(self):
        daily = np.random.default_rng(1).normal(0, 1, 2500)
        level = np.concatenate([[0], np.cumsum(daily)])
        sample = mh.simulate(daily, level[10:] - level[:-10], 10)
        self.assertAlmostEqual(float(np.std(sample)), 10 ** 0.5, delta=0.6)

    def test_report_for_a_spread_and_nothing_for_other_questions(self):
        rng, days = np.random.default_rng(2), [NOW.date() - timedelta(days=i) for i in range(1800, 1, -1)]
        days = [d for d in days if d.weekday() < 5]

        async def prices(_client, _symbol, _now):
            path = 100 * np.exp(np.cumsum(rng.normal(0, .01, len(days))))
            return {d: (float(v), float(v) * 1.01) for d, v in zip(days, path)}

        with mock.patch.object(mh, "_yahoo", prices):
            text = asyncio.run(mh.describe("How much will NQ exceed ES?", SPREAD, CLOSE, RESOLVE, NOW))
        self.assertIn("over 10 trading days", text)
        self.assertIn("97.5%:", text)
        self.assertEqual(asyncio.run(mh.describe("Will X happen?", "", CLOSE, RESOLVE, NOW)), "")


if __name__ == "__main__":
    unittest.main()
