import asyncio
import json
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from unittest.mock import patch

import agentic
from agent_tools import Toolbox, calc, change_table, newest_public_record, passages
from backtest import scoring
from backtest.dataset import assign_splits

ASOF = datetime(2026, 11, 30, 18, 0, tzinfo=timezone.utc)


def question(kind="binary", **extra):
    from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion

    base = dict(question_text="Q?", page_url="https://x/1", id_of_post=1)
    if kind == "binary":
        return BinaryQuestion(**base)
    if kind == "mc":
        return MultipleChoiceQuestion(**base, options=["A", "B", "C"])
    return NumericQuestion(**base, lower_bound=0, upper_bound=100, open_lower_bound=True, open_upper_bound=True,
                           zero_point=None, **extra)


def reply(name=None, args=None, content=None):
    calls = [NS(id="1", function=NS(name=name, arguments=json.dumps(args)),
                model_dump=lambda: {"id": "1", "type": "function", "function": {"name": name, "arguments": "{}"}})]
    return NS(choices=[NS(message=NS(content=content, tool_calls=calls if name else None))], _hidden_params={"response_cost": 0.1})


class Scripted:
    """Stands in for KeyedCaller: returns the given replies in order."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    async def __call__(self, provider, **kwargs):
        self.seen.append(json.loads(json.dumps(kwargs["messages"])))
        return self.replies.pop(0)


class CalcTests(unittest.TestCase):
    def test_arithmetic(self):
        self.assertAlmostEqual(calc("94.2 + 21.5 + 2^3"), 123.7)
        self.assertAlmostEqual(calc("normcdf(0)"), 0.5)
        self.assertAlmostEqual(calc("poisson_cdf(2, 2)"), 0.6767, places=4)

    def test_code_is_refused(self):
        for bad in ("__import__('os')", "(1).__class__", "open('x')", "[1]*9", "9**999", "a+1", "'a'*3"):
            with self.assertRaises((ValueError, SyntaxError)):
                calc(bad)


class AsOfTests(unittest.TestCase):
    """Outcomes must not be reachable through the tools in a backtest."""

    def run_tool(self, name, args, payload):
        box, sent = Toolbox(ASOF), {}

        async def fake(url, params, label, headers=None):
            sent.update(params)
            return payload

        with patch.object(box, "_json", fake):
            return asyncio.run(box.call(name, args)), sent

    def test_prices_stop_before_the_forecast_day(self):
        days = [datetime(2026, 11, d, 15, tzinfo=timezone.utc).timestamp() for d in (26, 27, 28, 29, 30)]
        payload = {"chart": {"result": [{"meta": {"gmtoffset": 0, "currency": "USD", "regularMarketPrice": 999},
                                         "timestamp": days, "indicators": {"quote": [{"close": [1, 2, 3, 4, 777]}]}}]}}
        text, _ = self.run_tool("price_history", {"symbol": "X", "horizon_days": 3}, payload)
        self.assertIn("2026-11-29", text)
        self.assertNotIn("777", text)
        self.assertNotIn("999", text)

    def test_monthly_statement_is_hidden_until_published(self):
        rows = {"data": [{"record_date": "2026-11-30", "x": "182.6"}, {"record_date": "2026-10-31", "x": "404"}]}
        text, sent = self.run_tool("treasury_fiscal_data", {
            "endpoint": "v1/accounting/mts/mts_table_1", "fields": "x", "filter": "", "rows": 5}, rows)
        self.assertNotIn("182.6", text)
        self.assertIn("404", text)
        self.assertIn("record_date:lte:2026-11-14", sent["filter"])

    def test_daily_statement_appears_only_after_its_release(self):
        utc = lambda *a: datetime(*a, tzinfo=timezone.utc)  # noqa: E731
        dts = "/v1/accounting/dts/operating_cash_balance"
        # Friday 27 Nov 2026 is published on Monday 30 Nov at 4 pm ET.
        self.assertEqual(newest_public_record(dts, utc(2026, 11, 30, 18)).isoformat(), "2026-11-26")
        self.assertEqual(newest_public_record(dts, utc(2026, 11, 30, 23)).isoformat(), "2026-11-29")
        self.assertEqual(newest_public_record(dts, utc(2026, 11, 26, 23)).isoformat(), "2026-11-24")

    def test_fred_uses_the_vintage_of_the_day_before(self):
        box, sent = Toolbox(ASOF), {}

        async def fake(url, params, label, headers=None):
            sent.update(params)
            return {"observations": [{"date": "2026-11-01", "value": "1"}]}

        with patch.object(box, "_json", fake), patch("agent_tools._key", return_value="k"):
            asyncio.run(box.call("fred_series", {"series_id": "ICSA", "steps_ahead": 1}))
        self.assertEqual((sent["realtime_start"], sent["realtime_end"]), ("2026-11-29", "2026-11-29"))

    def test_later_archive_copies_are_refused(self):
        box = Toolbox(ASOF)

        async def fake(url, params, label, headers=None):
            return [["timestamp", "original"], ["20261205000000", "https://a.org/"]]

        with patch.object(box, "_json", fake):
            text = asyncio.run(box.call("open_page", {"url": "https://a.org/", "find": ""}))
        self.assertIn("no archived copy", text)

    def test_errors_never_show_urls_with_keys(self):
        import httpx

        box = Toolbox()

        async def fake(*a, **k):
            raise httpx.ConnectError("https://api/?api_key=SECRET")

        with patch.object(box, "_json", fake), patch("agent_tools._key", return_value="SECRET"):
            text = asyncio.run(box.call("fred_search", {"text": "cpi"}))
        self.assertNotIn("SECRET", text)

    def test_live_pages_refuse_internal_addresses_before_any_request(self):
        from unittest.mock import AsyncMock

        with patch("agent_tools.fetch_page", AsyncMock(return_value="page")) as fetch:
            for url in ("http://127.0.0.1/", "http://169.254.169.254/latest/meta-data", "http://10.0.0.5/",
                        "http://[::1]/", "http://localhost./", "file:///etc/passwd",
                        "https://www.metaculus.com./questions/1/", "https://METACULUS.com/"):
                text = asyncio.run(Toolbox().call("open_page", {"url": url, "find": ""}))
                self.assertIn("Tool error", text, url)
            fetch.assert_not_called()
            self.assertEqual(asyncio.run(Toolbox().call("open_page", {"url": "https://8.8.8.8/", "find": ""})), "page")

    def test_helpers(self):
        self.assertIn("50%", change_table([float(i % 7 + 1) for i in range(60)], 2, True))
        self.assertIn("needle", passages("x " * 9000 + "needle" + " y" * 9000, "needle", 2000))


class AgentTests(unittest.TestCase):
    def test_tool_then_submit_keeps_transcript_append_only(self):
        call = Scripted(reply("calc", {"expression": "1+1"}), reply("submit_forecast", {"probability": 0.3, "rationale": "r"}))
        r = asyncio.run(agentic.run_agent(question(), "p", agentic.AgentSpec("opus"), Toolbox(ASOF), call))
        self.assertEqual((r.forecast, r.error, r.rounds), (0.3, None, 2))
        self.assertEqual(call.seen[1][: len(call.seen[0])], call.seen[0])
        self.assertEqual(r.tools[0]["tool"], "calc")

    def test_invalid_submission_is_sent_back(self):
        call = Scripted(reply("submit_forecast", {"probability": 7, "rationale": ""}),
                        reply("submit_forecast", {"probability": 1.0, "rationale": ""}))
        r = asyncio.run(agentic.run_agent(question(), "p", agentic.AgentSpec("gpt"), Toolbox(ASOF), call))
        self.assertEqual(r.forecast, agentic.PROB_CEIL)

    def test_numeric_submission_becomes_a_cdf(self):
        q = question("num")
        values = [10, 14, 18, 24, 31, 44, 50, 56, 69, 76, 82, 86, 90]
        cdf = agentic.to_forecast(q, {"percentile_values": values})
        self.assertEqual(len(cdf), 201)
        self.assertAlmostEqual(agentic.cdf_quantile(q, cdf, 0.5), 50, delta=1)
        with self.assertRaises(ValueError):
            agentic.to_forecast(q, {"percentile_values": values[::-1]})

    def test_referee_outside_the_team_range_is_ignored(self):
        def agent(p):
            return reply("submit_forecast", {"probability": p, "rationale": ""})

        specs = agentic.parse_specs("opus:high,gpt:high")
        wild = asyncio.run(agentic.forecast_question(question(), "r", specs, specs[0], Scripted(agent(.1), agent(.2), agent(.9)), ASOF))
        self.assertAlmostEqual(wild.final, 0.15)
        calm = asyncio.run(agentic.forecast_question(question(), "r", specs, specs[0], Scripted(agent(.1), agent(.2), agent(.12)), ASOF))
        self.assertEqual((calm.final, calm.method), (0.12, "referee"))

    def test_too_few_agents_raise_so_the_caller_falls_back(self):
        class Broken:
            async def __call__(self, *a, **k):
                raise RuntimeError("down")

        with self.assertRaises(RuntimeError):
            asyncio.run(agentic.forecast_question(question(), "r", agentic.parse_specs("opus,gpt"), None, Broken(), ASOF))

    def test_multiple_choice(self):
        q = question("mc")
        probs = agentic.to_forecast(q, {"probabilities": [1, 0, 0]})
        self.assertAlmostEqual(sum(probs), 1)
        self.assertGreater(min(probs), 0.005)
        self.assertAlmostEqual(sum(agentic.combine(q, [probs, [0.2, 0.5, 0.3]])), 1)


class ScoringTests(unittest.TestCase):
    def test_binary_delta(self):
        row = {"type": "binary", "resolution": "no"}
        self.assertAlmostEqual(scoring.delta(row, 0.2, [0.4, 0.6]), 100 * 0.6931, places=1)

    def test_discrete_bucket(self):
        row = {"type": "discrete", "resolution": "2.0", "scaling": {"range_min": -0.5, "range_max": 3.5, "zero_point": None}}
        self.assertAlmostEqual(scoring.outcome_probability(row, [0, .1, .3, .9, 1]), 0.6)

    def test_groups_stay_in_one_split(self):
        rows = [{"post_id": i, "question_id": i, "type": "binary", "title": t} for i, t in enumerate(
            ["Will Apple close above 300?", "Will Apple close above 310?", "Who wins the Oslo chess final?",
             "Will rain fall in Lima?", "Does Peru elect Keiko?", "Is Mars visible?"])]
        s = assign_splits(rows)
        self.assertEqual(s[0], s[1])
        self.assertEqual(s, assign_splits(rows[::-1]))


if __name__ == "__main__":
    unittest.main()
