import asyncio
import json
import math
import unittest
from types import SimpleNamespace

import data_desk
from agent_tools import Toolbox, passages
from backtest import shadow


def reply(*items):
    return SimpleNamespace(output=list(items), usage=None)


class DataDeskTests(unittest.TestCase):
    def test_desk_uses_tools_then_reports(self):
        seen = []
        turns = [reply({"type": "reasoning", "id": "r"}, {"type": "web_search_call", "id": "w"},
                       {"type": "function_call", "call_id": "c1", "name": "calc", "arguments": json.dumps({"expression": "2+3"})}),
                 reply({"type": "message", "content": [{"type": "output_text", "text": "Latest value 5."}]})]

        async def call(pool, **kwargs):
            seen.append([dict(i) for i in kwargs["input"]])
            return turns[len(seen) - 1]

        report = asyncio.run(data_desk.investigate("Question: x", call=call))
        self.assertEqual((report.text, report.error, report.rounds, report.searches), ("Latest value 5.", None, 2, 1))
        self.assertEqual(seen[1][-1], {"type": "function_call_output", "call_id": "c1", "output": "5"})
        self.assertIn("No probabilities".lower(), data_desk.RULES.lower())

    def test_desk_failure_is_quiet_and_rounds_are_capped(self):
        async def boom(pool, **kwargs):
            raise RuntimeError("secret detail")

        self.assertEqual(asyncio.run(data_desk.investigate("q", call=boom)).error, "RuntimeError")
        choices = []

        async def loop(pool, **kwargs):
            choices.append(kwargs["tool_choice"])
            return reply({"type": "function_call", "call_id": "c", "name": "calc", "arguments": "{bad"})

        report = asyncio.run(data_desk.investigate("q", call=loop, max_rounds=3))
        self.assertEqual((choices, report.error), (["auto", "auto", "none"], "no report"))

    def test_series_stats_and_tail(self):
        box = Toolbox()
        out = asyncio.run(box.call("series_stats", {"values": list(range(60)), "steps_ahead": 2, "relative": False}))
        self.assertIn("50%: 61", out)
        self.assertIn("Tool error", asyncio.run(box.call("series_stats", {"values": [1], "steps_ahead": 2, "relative": False})))
        self.assertTrue(passages("a" * 20000 + "newest", "TAIL").endswith("newest"))


class ShadowTests(unittest.TestCase):
    def test_claude_section_is_cut_out_of_the_posted_research(self):
        text = "# RESEARCH\n## Report 1 Research\n### Web research (Claude)\nFact A\n### detail\nmore\n### Web research (GPT)\nFact B"
        self.assertEqual(shadow.claude_section(text), "Fact A\n### detail\nmore")
        self.assertEqual(shadow.claude_section("nothing"), "")

    def test_compare_uses_medians_and_skips_unresolved(self):
        row = {"post_id": 1, "type": "binary", "resolution": "yes", "base": [0.4, 0.5, 0.6], "with_desk": [0.7, 0.8, 0.9]}
        gains = shadow.compare([row, row | {"post_id": 2, "resolution": None}, row | {"post_id": 3, "with_desk": None}])
        self.assertEqual(list(gains["with_desk"]), [1])
        self.assertAlmostEqual(gains["with_desk"][1], 100 * math.log(0.8 / 0.5))

    def test_exported_rows_hold_no_outcome_in_the_question(self):
        post = {"id": 1, "title": "t", "question": {"id": 2, "type": "binary", "resolution": "yes", "my_forecasts": {"history": [{"forecast_values": [0.3, 0.7]}]}}}
        row = shadow.row_from_post(post)
        self.assertEqual(row["submitted"], [0.3, 0.7])
        self.assertNotIn("resolution", row["post"]["question"])
        self.assertNotIn("my_forecasts", row["post"]["question"])
