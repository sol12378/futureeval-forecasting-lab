"""Connects the research agents to the live bot.

For every question two methods run side by side on the same moment and the same shared research:
  classic  the previous bot (4 Claude + 4 GPT forecasts on the shared research, combined by median)
  team     independent research agents (live_agents.py) checked by a referee
The submitted forecast is chosen by SUBMIT_METHOD: blend (average of both, default), team or classic.
If one method fails, the other one is submitted. All variants are kept in the private comment (method_record.py),
so the methods can be compared on exactly the same questions once those have resolved.
"""
from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

import agentic
import live_agents
import method_record
from budget_guard import BudgetExceeded, question_key

logger = logging.getLogger(__name__)

METHODS = ("blend", "team", "classic")
MAX_PARALLEL_AGENTS = 16
SUBMIT_MARGIN_S = 20 * 60  # keep this long before a question closes for the referee and the submission
MIN_TEAM_TIME_S = 4 * 60


@dataclass
class TeamRun:
    agents: list = field(default_factory=list)
    referee: object = None
    final: object = None
    method: str = "none"


def submit_method(env=None) -> str:
    value = ((os.environ if env is None else env).get("SUBMIT_METHOD") or "blend").strip().lower()
    if value not in METHODS:
        raise ValueError(f"SUBMIT_METHOD must be one of {METHODS}")
    return value


def to_native(question, value):
    """Prediction of the live bot -> probability, option list or CDF."""
    if hasattr(value, "predicted_options"):
        by_name = {o.option_name: o.probability for o in value.predicted_options}
        return [by_name[o] for o in question.options]
    if hasattr(value, "get_cdf"):
        return [p.percentile for p in value.get_cdf()]
    return float(value)


def to_prediction(question, native):
    """The reverse: what forecasting-tools submits. Raises if Metaculus would refuse it."""
    from forecasting_tools import NumericDistribution, Percentile, PredictedOptionList

    kind = agentic.kind_of(question)
    if kind == "binary":
        return float(native)
    if kind == "multiple_choice":
        total = sum(native)
        return PredictedOptionList(predicted_options=[
            {"option_name": o, "probability": p / total} for o, p in zip(question.options, native)])
    grid = NumericDistribution.from_question(
        [Percentile(percentile=0.1, value=agentic._bound(question, False)), Percentile(percentile=0.9, value=agentic._bound(question, True))],
        question)
    xs = [grid._cdf_location_to_nominal_location(i / (len(native) - 1)) for i in range(len(native))]
    points = [Percentile(value=x, percentile=p) for x, p in zip(xs, native)]
    try:  # these curves were already put into Metaculus' form once; doing it again would shift them slightly
        dist = NumericDistribution.from_question(points, question, standardize_cdf=False)
        dist.get_cdf()
    except Exception:  # noqa: BLE001 - let the library repair the curve
        dist = NumericDistribution.from_question(points, question)
        dist.get_cdf()
    return dist


class TeamMixin:
    """Mixed into GuardedBot, before the forecasting-tools template."""

    team_arms: tuple = ()
    team_referee: bool = False
    team_models: dict = {}
    submit_as: str = "blend"
    stage: str = ""  # Market Pulse: "initial" or "final"
    key_pools: dict = {}

    # ------------------------------------------------------------ per-question state
    def _team_state(self, question) -> dict:
        states = self.__dict__.setdefault("_team_states", {})
        return states.setdefault(question_key(question), {"made": [], "task": None, "ready": None, "note": "", "result": None})

    def _new_team_state(self, question) -> dict:
        self.__dict__.setdefault("_team_states", {}).pop(question_key(question), None)
        return self._team_state(question)

    def _agent_gate(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if getattr(self, "_agent_gate_loop", None) is not loop:
            self._agent_gate_sem, self._agent_gate_loop = asyncio.Semaphore(MAX_PARALLEL_AGENTS), loop
        return self._agent_gate_sem

    def _provider_ok(self, provider: str) -> bool:
        guard = self.budget_guard
        return guard is None or provider not in guard.paced or not guard.provider_exhausted(provider)

    # ------------------------------------------------------------ running the agents
    async def _run_team(self, question, ready: asyncio.Future) -> TeamRun:
        out, closes = TeamRun(), getattr(question, "close_time", None)
        limit = live_agents.TIME_LIMIT_S
        if closes is not None:
            closes = closes if closes.tzinfo else closes.replace(tzinfo=timezone.utc)
            limit = min(limit, (closes - datetime.now(timezone.utc)).total_seconds() - SUBMIT_MARGIN_S)
        if limit < MIN_TEAM_TIME_S:
            out.method = "no time"
            return out

        async def one(arm):
            research = "" if arm.blind else await ready
            async with self._agent_gate():
                self._guard(f"agent for {question.page_url}")
                return await live_agents.run_arm(
                    question, live_agents.forecaster_prompt(question, research, arm.blind, datetime.now(timezone.utc)), arm,
                    self.team_models[arm.provider], self.key_pools.get(arm.provider), self.budget_guard, time_limit=limit)

        arms = [a for a in self.team_arms if self._provider_ok(a.provider)]
        got = await asyncio.gather(*(one(a) for a in arms), return_exceptions=True)
        out.agents = [r for r in got if not isinstance(r, BaseException)]
        good = [r for r in out.agents if r.forecast is not None]
        if not good:
            out.method = "all agents failed"
            return out
        out.final, out.method = agentic.combine(question, [r.forecast for r in good]), f"median of {len(good)}"
        if self.team_referee and len(good) >= 2 and self._provider_ok("anthropic"):
            try:
                self._guard(f"referee for {question.page_url}")
                out.referee = await live_agents.referee(question, await ready, good, self.team_models["anthropic"],
                                                        self.key_pools.get("anthropic"), self.budget_guard)
            except BudgetExceeded:
                return out
            if out.referee.forecast is not None and agentic.within_range(question, out.referee.forecast, [r.forecast for r in good]):
                out.final, out.method = out.referee.forecast, "referee"
        return out

    async def _team_result(self, question) -> TeamRun:
        state = self._team_state(question)
        if state["task"] is None:
            return TeamRun()
        try:
            return await state["task"]
        except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 - the classic forecast stands
            logger.warning("agent team failed for %s (%s)", question.page_url, type(exc).__name__)
            return TeamRun(method=type(exc).__name__)

    # ------------------------------------------------------------ hooks into the template bot
    async def _research_and_make_predictions(self, question):
        from forecasting_tools import ReasonedPrediction
        from forecasting_tools.data_models.forecast_report import ResearchWithPredictions

        state = self._new_team_state(question)
        state["ready"] = asyncio.get_running_loop().create_future()
        if self.team_arms:
            state["task"] = asyncio.create_task(self._run_team(question, state["ready"]))
        try:
            return await super()._research_and_make_predictions(question)
        except Exception as exc:
            if not state["ready"].done():
                state["ready"].set_result("")  # the agents go on without the shared research
            team = await self._team_result(question)
            if team.final is None:
                raise
            logger.warning("classic forecast failed for %s (%s); using the agents", question.page_url, type(exc).__name__)
            state["classic_failed"] = type(exc).__name__
            return ResearchWithPredictions(research_report="(shared research failed)", summary_report="(shared research failed)", predictions=[
                ReasonedPrediction(prediction_value=to_prediction(question, team.final), reasoning="Research agents only.")])

    def _share_research(self, question, research: str) -> str:
        ready = self._team_state(question)["ready"]
        if ready is not None and not ready.done():
            ready.set_result(research)
        return research

    async def _handle_errors_in__run_individual_question(self, all_predictions, research_errors, all_errors, exception_group):
        if all_predictions and len(all_predictions) < self.expected_total_predictions * self.required_successful_predictions and self.team_arms:
            return  # decided in _combine_methods: too few classic forecasts only matter if the agents failed as well
        await super()._handle_errors_in__run_individual_question(all_predictions, research_errors, all_errors, exception_group)

    async def _combine_methods(self, question, classic, count: int):
        """Classic ensemble + agent team -> the forecast to submit, plus the record of every variant."""
        state, team = self._team_state(question), await self._team_result(question)
        enough = count >= self.expected_total_predictions * self.required_successful_predictions and not state.get("classic_failed")
        if team.final is None and not enough:
            raise ValueError(f"only {count} classic forecasts and no agent forecast")
        old, used = (to_native(question, classic) if enough else None), "classic"
        final, native = classic, old
        try:
            if team.final is not None and (not enough or self.submit_as == "team"):
                native, used = team.final, "team"
            elif team.final is not None and self.submit_as == "blend":
                native, used = agentic.combine(question, [old, team.final], "mean"), "blend"
            if used != "classic":
                final = to_prediction(question, native)
                native = to_native(question, final)  # record exactly what is submitted
        except Exception as exc:  # noqa: BLE001 - never lose a submission to the mixing step
            if not enough:
                raise
            logger.warning("combining methods failed for %s (%s)", question.page_url, type(exc).__name__)
            final, native, used = classic, old, "classic"
        self._record_methods(question, state, team, old, native, used)
        return final

    def _record_methods(self, question, state, team: TeamRun, old, native, used: str) -> None:
        try:
            variants = {"submitted": native, "classic": old, "team": team.final}
            for maker in ("claude", "gpt"):
                made = [v for m, v in state["made"] if m == maker]
                if made:
                    variants[f"classic_{maker}"] = agentic.combine(question, made)
            good = [a for a in team.agents if a.forecast is not None]
            variants.update({a.spec: a.forecast for a in good})
            if good:
                variants["agents_median"] = agentic.combine(question, [a.forecast for a in good])
            agents = [*team.agents, *([team.referee] if team.referee else [])]
            if team.referee is not None and team.referee.forecast is not None:
                variants["referee"] = team.referee.forecast
            record = method_record.dump(used, variants, agents, team_method=team.method, stage=self.stage, models=self.team_models,
                                        classic_forecasts=len(state["made"]), agent_method=live_agents.AGENT_METHOD,
                                        views={a.spec: a.views for a in good if a.views}, code=os.environ.get("GITHUB_SHA", "")[:12])
            reasons = "\n\n".join(f"### {a.spec}\n{agentic.describe(question, a.forecast)}\n{a.rationale}" for a in agents if a.forecast is not None)
            state["note"] = (f"## Research agents\n{reasons}\n\n" if reasons else "") + record
        except Exception as exc:  # noqa: BLE001 - the record must not cost a submission
            logger.warning("method record failed for %s (%s)", question.page_url, type(exc).__name__)
        costs = self.__dict__.setdefault("team_costs", {})
        for a in [*team.agents, *([team.referee] if team.referee else [])]:
            kind = a.spec.rsplit("_", 1)[0] if a.spec != "referee" else "referee"
            entry = costs.setdefault(kind, [0, 0.0])
            entry[0], entry[1] = entry[0] + 1, round(entry[1] + a.cost, 4)
        failed = [f"{a.spec}:{a.error}" for a in team.agents if a.forecast is None]
        state["result"] = {"method": used, "agents": len([a for a in team.agents if a.forecast is not None]), "agents_failed": failed}
        depth = ", ".join(f"{a.spec} {a.rounds}r/{len(a.tools)}t/${a.cost:.2f}" for a in [*team.agents, *([team.referee] if team.referee else [])])
        print(f"agents for {question.page_url} (rounds/tool calls/cost): {depth or 'none'}")
        print(f"methods for {question.page_url}: submitted={used}, team={team.method}, "
              f"agents ok={len(team.agents) - len(failed)}/{len(team.agents)} {failed or ''}, classic forecasts={len(state['made'])}, "
              f"agents cost ${sum(a.cost for a in team.agents) + (team.referee.cost if team.referee else 0):.2f}")
