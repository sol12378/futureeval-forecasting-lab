import asyncio
import json
import math
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from unittest import mock

import agent_team
import agentic
import live_agents
import main
import method_record
import team_budget
from backtest import live_report
from budget_guard import BudgetGuard
from tests.test_agentic import question

NOW = datetime(2027, 1, 10, 12, tzinfo=timezone.utc)
COSTS = {"classic_claude": 0.9, "classic_gpt": 0.33, "claude_agent": 1.1, "gpt_agent": 0.3, "referee": 0.4}


def claude_reply(*blocks, stop="tool_use", **extra):
    return {"content": list(blocks), "stop_reason": stop, "usage": {"input_tokens": 1000, "output_tokens": 100}, **extra}


def use(name, **args):
    return {"type": "tool_use", "id": "t1", "name": name, "input": args}


class LiveAgentTests(unittest.TestCase):
    def run_claude(self, *replies, guard=None):
        sent, left = [], list(replies)

        async def call(body, pool):
            sent.append(json.loads(json.dumps(body)))
            return left.pop(0)

        result = live_agents.AgentResult("claude_agent_1")
        asyncio.run(live_agents.run_claude(question(), "p", live_agents.Arm("claude_agent_1", "anthropic"), "anthropic/claude-opus-5-6",
                                           result, live_agents.Toolbox(), None, guard, 6, call))
        return result, sent

    def test_server_search_pause_then_own_tool_then_submit(self):
        guard = mock.Mock()
        search = {"type": "server_tool_use", "id": "s", "name": "web_search", "input": {}}
        result, sent = self.run_claude(
            claude_reply(search, stop="pause_turn", container={"id": "c1"}),
            claude_reply(use("calc", expression="1+1")),
            claude_reply(use("submit_forecast", probability=0.3, rationale="r")), guard=guard)
        self.assertEqual((result.forecast, result.rationale, result.rounds), (0.3, "r", 3))
        self.assertEqual(sent[1]["container"], "c1")
        self.assertEqual([m["role"] for m in sent[1]["messages"]], ["user", "assistant"])  # a paused turn is sent back as it is
        self.assertEqual(sent[2]["messages"][-1]["content"][0]["content"][:1], "2")
        self.assertEqual(sent[2]["messages"][:2], sent[1]["messages"][:2])  # append-only
        self.assertAlmostEqual(result.cost, 3 * (1000 * 4e-6 + 100 * 2e-5))
        self.assertEqual(guard.add_cost.call_count, 3)

    def test_three_views_are_asked_for_and_only_the_last_is_submitted(self):
        prompt = live_agents.forecaster_prompt(question(), "SHARED", False, NOW)
        self.assertIn("Only E3 is submitted", prompt)
        self.assertNotIn("Only E3 is submitted", live_agents.referee_prompt(question(), "", [], NOW))
        result, sent = self.run_claude(claude_reply(use("submit_forecast", outside_view=0.1, mechanics=0.2, probability=0.6, rationale="r")))
        self.assertEqual((result.forecast, result.views), (0.6, {"outside_view": 0.1, "mechanics": 0.2}))
        submit = next(t for t in sent[0]["tools"] if t["name"] == "submit_forecast")["input_schema"]
        self.assertEqual(list(submit["properties"]), ["outside_view", "mechanics", "probability", "rationale"])
        self.assertEqual(submit["required"], list(submit["properties"]))
        plain = next(t for t in live_agents.claude_tools(question()) if t["name"] == "submit_forecast")["input_schema"]
        self.assertEqual(list(plain["properties"]), ["probability", "rationale"])  # the referee keeps the plain form

    def test_a_missing_view_does_not_cost_the_forecast(self):
        result, _sent = self.run_claude(claude_reply(use("submit_forecast", probability=0.3, rationale="r")))
        self.assertEqual((result.forecast, result.views), (0.3, {}))

    def test_budget_notice_travels_inside_the_tool_result(self):
        _result, sent = self.run_claude(*[claude_reply(use("calc", expression="1+1")) for _ in range(5)],
                                        claude_reply(use("submit_forecast", probability=0.3, rationale="r")))
        last = sent[-1]["messages"][-1]["content"]
        self.assertEqual([b["type"] for b in last], ["tool_result"])
        self.assertIn("Call submit_forecast now", last[0]["content"])

    def test_metaculus_is_blocked_and_price_includes_searches(self):
        self.assertTrue(all("metaculus.com" in t["blocked_domains"] for t in live_agents.claude_tools(question())[:2]))
        cost = live_agents.claude_cost("claude-opus-5-6", {"input_tokens": 0, "output_tokens": 0, "server_tool_use": {"web_search_requests": 3}})
        self.assertAlmostEqual(cost, 0.03)
        self.assertEqual(live_agents.claude_cost("unknown-model", {"input_tokens": 1}), 0.5)

    def test_failure_is_returned_not_raised(self):
        async def broken(*_a, **_k):
            raise live_agents.ApiError("secret detail")

        with mock.patch.object(live_agents, "run_gpt", broken):
            got = asyncio.run(live_agents.run_arm(question(), "p", live_agents.Arm("gpt_agent_1", "openai"), "openai/gpt-6.2-sol"))
        self.assertEqual((got.forecast, got.error), (None, "ApiError"))

    def test_gpt_loop(self):
        replies = [NS(output=[{"type": "web_search_call", "id": "w"}, {"type": "function_call", "call_id": "1", "name": "calc", "arguments": '{"expression":"2*3"}'}]),
                   NS(output=[{"type": "function_call", "call_id": "2", "name": "submit_forecast", "arguments": '{"probability":0.7,"rationale":"x"}'}])]

        async def call(_pool, **kwargs):
            return replies.pop(0)

        result = live_agents.AgentResult("gpt_agent_1")
        asyncio.run(live_agents.run_gpt(question(), "p", live_agents.Arm("gpt_agent_1", "openai"), "openai/gpt-6.2-sol", result,
                                        live_agents.Toolbox(), None, None, 5, call))
        self.assertEqual(result.forecast, 0.7)

    def test_team_alternates_shared_and_blind(self):
        self.assertEqual([a.blind for a in live_agents.team(3, 1)], [False, True, False, False])
        self.assertNotIn("SHARED", live_agents.forecaster_prompt(question(), "SHARED", True, NOW))
        self.assertIn("SHARED", live_agents.forecaster_prompt(question(), "SHARED", False, NOW))


class ConversionTests(unittest.TestCase):
    def test_forecasts_survive_the_round_trip(self):
        values = [10, 14, 18, 24, 31, 44, 50, 56, 69, 76, 82, 86, 90]
        for q, args in ((question(), {"probability": .3}), (question("mc"), {"probabilities": [.5, .3, .2]}),
                        (question("num"), {"percentile_values": values}), (question("num", cdf_size=21), {"percentile_values": values})):
            native = agentic.to_forecast(q, args)
            back = agent_team.to_native(q, agent_team.to_prediction(q, native))
            self.assertLess(float(max(abs(a - b) for a, b in zip([native] if isinstance(native, float) else native,
                                                                 [back] if isinstance(back, float) else back))), 1e-3)


class TeamTests(unittest.TestCase):
    """The whole path of one question with fake research, forecasts and agents; nothing is posted."""

    def ask(self, q=None, classic=0.2, agents=(0.4, 0.6), referee=0.5, submit="blend", fail_classic=0, arms=None):
        q = q or question()
        llms = {k: "x" for k in ("default", "parser", "summarizer", "claude_parser", "gpt_forecaster")} | {"researcher": "no_research"}
        bot = main.GuardedBot(llms=llms, predictions_per_research_report=4, research_reports_per_question=1, publish_reports_to_metaculus=False,
                              enable_summarize_research=False)
        bot.forecaster_plan, bot.research_sources, bot.submit_as = ("claude", "gpt"), (), submit
        bot.team_arms = tuple(live_agents.team(len(agents), 0)) if arms is None else arms
        bot.team_referee, bot.team_models = referee is not None, {"anthropic": "anthropic/claude-opus-5-6", "openai": "openai/gpt-6.2-sol"}
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        bot.budget_guard = guard = BudgetGuard.from_env("tournament", {"LEDGER_DIR": folder.name})
        calls = []

        async def one_classic(_self, _q, _r):
            calls.append(1)
            if len(calls) <= fail_classic:
                raise RuntimeError("model down")
            return main.ReasonedPrediction(prediction_value=classic, reasoning="why")

        async def one_agent(_q, prompt, arm, model, pool=None, guard=None, **_k):
            i = int(arm.name[-1]) - 1
            return agentic.AgentResult(arm.name, agents[i], "because", 1.0, error=None if agents[i] is not None else "ApiError")

        async def one_referee(*_a, **_k):
            return agentic.AgentResult("referee", referee, "settled", 0.4)

        with mock.patch.object(main.FallTemplateBot2026, "_make_prediction", one_classic), \
                mock.patch.object(live_agents, "run_arm", one_agent), mock.patch.object(live_agents, "referee", one_referee):
            report = asyncio.run(bot._run_individual_question(q))
        return report, method_record.parse(report.explanation), guard, bot

    def test_blend_of_both_methods_and_record(self):
        report, record, guard, bot = self.ask()
        self.assertAlmostEqual(report.prediction, 0.35)
        self.assertEqual(record["submitted_as"], "blend")
        for name, value in {"submitted": .35, "classic": .2, "team": .5, "referee": .5, "agents_median": .5, "claude_agent_1": .4,
                            "claude_agent_2": .6, "classic_claude": .2, "classic_gpt": .2}.items():
            self.assertAlmostEqual(record["variants"][name], value, msg=name)
        self.assertEqual(bot.team_costs, {"claude_agent": [2, 2.0], "referee": [1, 0.4]})
        entry = json.dumps(list(guard.questions.values()))
        self.assertIn('"method": "blend"', entry)
        self.assertNotRegex(entry, r"0\.\d")  # the public ledger never holds a forecast

    def test_choice_of_method(self):
        self.assertAlmostEqual(self.ask(submit="team")[0].prediction, 0.5)
        self.assertAlmostEqual(self.ask(submit="classic")[0].prediction, 0.2)

    def test_without_agents_nothing_changes(self):
        report, record, _g, _b = self.ask(arms=())
        self.assertAlmostEqual(report.prediction, 0.2)
        self.assertEqual(record["submitted_as"], "classic")

    def test_each_method_covers_for_the_other(self):
        self.assertAlmostEqual(self.ask(agents=(None, None))[0].prediction, 0.2)
        self.assertAlmostEqual(self.ask(fail_classic=4)[0].prediction, 0.5)
        self.assertAlmostEqual(self.ask(fail_classic=3)[0].prediction, 0.5)  # one of four is not an ensemble
        with self.assertRaises(Exception):
            self.ask(agents=(None, None), fail_classic=4)

    def test_wild_referee_is_ignored(self):
        self.assertAlmostEqual(self.ask(referee=0.97, submit="team")[0].prediction, 0.5)

    def test_no_agents_when_the_question_is_about_to_close(self):
        q = question()
        q.close_time = datetime.now(timezone.utc) + timedelta(minutes=20)
        self.assertAlmostEqual(self.ask(q)[0].prediction, 0.2)

    def test_numbers(self):
        q = question("num")
        make = lambda shift: agentic.to_forecast(q, {"percentile_values": [v + shift for v in (10, 14, 18, 24, 31, 44, 50, 56, 69, 76, 82, 86, 90)]})  # noqa: E731
        report, record, _g, _b = self.ask(q, classic=agent_team.to_prediction(q, make(-5)), agents=(make(0), make(5)), referee=make(3))
        cdf = [p.percentile for p in report.prediction.get_cdf()]
        for got, wanted in zip(cdf, record["variants"]["submitted"]):
            self.assertAlmostEqual(got, wanted, places=5)

    def test_claude_alone_when_gpt_is_out_of_credit(self):
        bot = main.GuardedBot(llms={"default": "d", "parser": "gpt", "summarizer": "gpt", "claude_parser": "haiku", "researcher": "no_research"})
        with tempfile.TemporaryDirectory() as folder:
            bot.budget_guard = guard = BudgetGuard.from_env("tournament", {"LEDGER_DIR": folder})
            guard.paced |= {"anthropic", "openai"}
            bot.research_sources = ("claude_web", "gpt_web")
            guard.key_pools = {"openai": NS(empty=True, slot=1)}
            self.assertEqual(bot._first_round(), ["claude_web"])
            self.assertEqual(bot.get_llm("parser"), "haiku")
            guard.assert_can_spend()  # does not stop
            self.assertEqual(guard.level(), "ok")
            guard.key_pools["anthropic"] = NS(empty=True, slot=1)
            self.assertEqual(guard.level(), "hard")


class PacingTests(unittest.TestCase):
    def test_team_size_follows_the_money(self):
        rich = team_budget.decide({"anthropic": 388, "openai": 97}, 104, COSTS)
        self.assertEqual((rich.claude, rich.gpt, rich.referee), (2, 2, True))
        self.assertEqual(team_budget.decide({"anthropic": 100, "openai": 30}, 104, COSTS).claude, 0)
        last = team_budget.decide({"anthropic": 200, "openai": 50}, 5, COSTS)
        self.assertEqual((last.claude, last.gpt), (5, 3))

    def test_estimate_never_exceeds_the_allowance(self):
        for money in range(20, 800, 13):
            plan = team_budget.decide({"anthropic": money, "openai": money / 4}, 104, COSTS)
            if plan.claude:
                self.assertLessEqual(plan.cost["anthropic"] * 104, money + 1e-6)

    def test_expected_questions_of_the_month(self):
        season = ("FutureEval", datetime(2027, 1, 25, tzinfo=timezone.utc), datetime(2027, 5, 1, tzinfo=timezone.utc))
        self.assertAlmostEqual(team_budget.expected_questions([season], 2, NOW), 2 + 7 * 4.0)
        self.assertEqual(team_budget.expected_questions([], 0, NOW), 1)

    def test_minibench_only_gets_what_the_larger_competitions_leave(self):
        costs = team_budget.PRIOR
        for claude, gpt, main_n, mini_n in ((365, 88, 62, 125), (388, 97, 133, 126), (388, 97, 91, 140), (388, 97, 40, 0.5)):
            first, second = team_budget.split({"anthropic": claude, "openai": gpt}, main_n, mini_n, costs)
            self.assertGreaterEqual(first.claude, second.claude)
            self.assertLessEqual(main_n * first.cost["anthropic"] + mini_n * second.cost["anthropic"], claude)
            self.assertLessEqual(main_n * first.cost["openai"] + mini_n * second.cost["openai"], gpt)
        first, second = team_budget.split({"anthropic": 120, "openai": 20}, 130, 120, costs)
        self.assertIsNone(second)
        self.assertEqual(first.claude, 0)

    def test_switch(self):
        self.assertEqual([team_budget.parse_fixed(x) for x in ("", "off", "2,1")], [None, (0, 0), (2, 1)])
        for bad in ("9,9", "x"):
            with self.assertRaises(ValueError):
                team_budget.parse_fixed(bad)

    def test_costs_move_to_the_measured_average(self):
        with tempfile.TemporaryDirectory() as folder:
            os.makedirs(f"{folder}/runs/2027-01")
            with open(f"{folder}/runs/2027-01/a.json", "w") as f:
                json.dump({"mode": "tournament", "cost_usd": {}, "team": {"costs": {"claude_agent": [45, 90.0]}}}, f)
            from pathlib import Path

            self.assertAlmostEqual(team_budget.measured_costs(Path(folder), NOW)["claude_agent"], (5 * team_budget.PRIOR["claude_agent"] + 90) / 50)

    def test_date_window_switch(self):
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        for raw, wanted in ((f"{today}..{today}", True), ("2020-01-01..2020-02-01", False), ("true", True), ("false", False)):
            with mock.patch.dict(os.environ, {"X_SWITCH": raw}):
                self.assertIs(main._enabled("X_SWITCH"), wanted)


class PulseStageTests(unittest.TestCase):
    def test_initial_then_final_once(self):
        def q(hours, last=None):
            return NS(id_of_post=1, id_of_question=1, close_time=NOW + timedelta(hours=hours), already_forecasted=last is not None,
                      previous_forecasts=[NS(timestamp=NOW - timedelta(hours=last))] if last is not None else [])

        stage = lambda item, sent=(), final=(): main.pulse_stage(item, set(sent), set(final), NOW)  # noqa: E731
        self.assertEqual(stage(q(100)), "initial")
        self.assertIsNone(stage(q(100, 2), {"1:1"}))
        self.assertIsNone(stage(q(100), {"1:1"}))
        self.assertEqual(stage(q(5, 90), {"1:1"}), "final")
        self.assertEqual(stage(q(5)), "final")
        self.assertIsNone(stage(q(5, 90), {"1:1"}, {"1:1"}))
        self.assertIsNone(stage(q(3, 1)))  # already updated in the last hours, even if the ledger lost it


    def test_audit_reports_a_missing_final_forecast(self):
        def q(name, last):
            return NS(page_url=name, close_time=NOW - timedelta(hours=1), open_time=NOW - timedelta(days=5), already_forecasted=True,
                      previous_forecasts=[NS(timestamp=NOW - timedelta(hours=last))])

        self.assertEqual(main.find_missed_pulse([q("done", 3), q("first", 50)], NOW, 24), ["first (initial forecast only)"])


class ReportTests(unittest.TestCase):
    def rows(self, n, classic, team):
        return [{"post_id": i, "question_id": i, "title": f"Q{i}", "type": "binary", "project": "spring", "resolution": "yes",
                 "asof": "", "scores": {"spot_peer_score": 10.0}, "standing_values": [0.5, 0.5],
                 "record": {"variants": {"submitted": 0.5, "classic": classic, "team": team}, "agents": [{"name": "claude_agent_1", "cost": 1.0}]}}
                for i in range(n)]

    def test_scores_and_verdict(self):
        rows = self.rows(60, 0.5, 0.6)
        scores = live_report.peer_scores(rows[0])
        self.assertAlmostEqual(scores["classic"], 10.0)
        self.assertAlmostEqual(scores["team"], 10 + 18.23, places=1)
        self.assertIn("採用: 新方式", live_report.report(rows))
        self.assertIn("判定前", live_report.report(rows[:20]))
        self.assertIn("不採用", live_report.report(self.rows(60, 0.6, 0.5)))

    def test_record_that_differs_from_the_scored_forecast_is_left_out(self):
        rows = self.rows(3, .5, .6)
        rows[0]["standing_values"] = [0.1, 0.9]
        self.assertIn("除外 1問", live_report.report(rows))

    def test_smaller_teams_are_scored_against_the_whole(self):
        rows = self.rows(2, .5, .6)
        rows[0]["record"]["variants"].update(claude_agent_1=.4, claude_agent_2=.6, gpt_agent_1=.8)
        sizes = live_report.head_count(rows)  # the second question has no agents
        self.assertEqual({k: n for k, (n, _gain) in sizes.items()}, {1: 1, 2: 1})
        self.assertAlmostEqual(sizes[1][1], 100 * (math.log(.4) + math.log(.6) + math.log(.8) - 3 * math.log(.6)) / 3, places=1)
        self.assertIn("人数", live_report.report(rows))
        self.assertNotIn("人数", live_report.report(self.rows(2, .5, .6)))

    def test_range_hit(self):
        row = {"type": "numeric", "resolution": "50", "scaling": {"range_min": 0, "range_max": 100, "zero_point": None}}
        self.assertTrue(live_report.inside_80(row, [0, .3, .7, 1]))
        self.assertFalse(live_report.inside_80({**row, "resolution": "above_upper_bound"}, [0, .3, .7, .95]))


if __name__ == "__main__":
    unittest.main()
