"""Decides how many research agents each question gets, so that both monthly budgets are used up but never exceeded.

Every run recomputes, per provider:  allowance = money left this month / questions still expected this month
and picks the largest team whose estimated cost fits. Over- and underspending correct themselves on the next run.
Costs start from the estimates below and move to the measured averages in the public ledger.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from budget_guard import LedgerError, _iter_records, current_month, previous_month

# Questions opening per day (ledger, 21 Nov to 30 Dec 2026: season 4.0; MiniBench 59 a round; Market Pulse 65 a quarter).
RATES = {"FutureEval": 4.0, "MiniBench": 4.5, "Market Pulse": 0.75, "ACX": 0.0}  # ACX opens all at once
# First estimates; from the pilot of 2 January 2027 (7 test questions).
PRIOR = {"classic_claude": 0.75, "classic_gpt": 0.36, "claude_agent": 0.52, "gpt_agent": 0.30, "referee": 0.24}
PRIOR_WEIGHT = 5  # the estimates above count like this many measurements
MAX_CLAUDE_AGENTS, MAX_GPT_AGENTS = 5, 3
MAIN_TARGET = (3, 1)  # agents the competitions with real prizes get before MiniBench may use any
REFEREE_FROM = 2  # agents needed before a referee has something to settle


@dataclass(frozen=True)
class Plan:
    claude: int
    gpt: int
    referee: bool
    cost: dict[str, float]  # estimated dollars per question and provider
    note: str = ""


def measured_costs(ledger_dir, now: datetime) -> dict[str, float]:
    """Average cost of each part, from this and last month's tournament runs, steadied by the estimates."""
    sums = {k: [v * PRIOR_WEIGHT, PRIOR_WEIGHT] for k, v in PRIOR.items()}
    month = current_month(now)
    try:
        records = [r for m in (previous_month(month), month) for r in _iter_records(ledger_dir, m)]
    except LedgerError:
        records = []
    for record in records:
        parts = (record.get("team") or {}).get("costs") or {}
        for name, entry in parts.items():
            if name in sums and isinstance(entry, list) and len(entry) == 2:
                sums[name][0] += float(entry[1])
                sums[name][1] += int(entry[0])
    return {k: total / count for k, (total, count) in sums.items()}


def month_end(now: datetime) -> datetime:
    days = calendar.monthrange(now.year, now.month)[1]
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0) + timedelta(days=days)


def expected_questions(windows: list[tuple[str, datetime | None, datetime | None]], in_hand: int, now: datetime) -> float:
    """Questions in hand plus those still to open this month in each (label, start, close) window."""
    total, end = float(in_hand), month_end(now)
    for label, start, close in windows:
        begin, stop = max(now, start or now), min(end, close or end)
        total += RATES[label] * max((stop - begin).total_seconds(), 0.0) / 86400
    return max(total, 1.0)


def decide(remaining: dict[str, float], questions: float, costs: dict[str, float],
           most: tuple[int, int] = (MAX_CLAUDE_AGENTS, MAX_GPT_AGENTS), label: str = "Team pacing") -> Plan:
    allowance = {p: max(v, 0.0) / questions for p, v in remaining.items()}
    gpt = int((allowance["openai"] - costs["classic_gpt"]) / costs["gpt_agent"] + 1e-9)
    gpt = min(max(gpt, 0), most[1])
    claude, referee, spare = 0, False, allowance["anthropic"] - costs["classic_claude"]
    for n in range(most[0] + 1):
        with_referee = n + gpt >= REFEREE_FROM and n > 0
        if n * costs["claude_agent"] + (costs["referee"] if with_referee else 0) <= spare + 1e-9:
            claude, referee = n, with_referee
    cost = {"anthropic": costs["classic_claude"] + claude * costs["claude_agent"] + (costs["referee"] if referee else 0),
            "openai": costs["classic_gpt"] + gpt * costs["gpt_agent"]}
    note = (f"{label}: ~{questions:.0f} question(s) expected this month; Claude ${remaining['anthropic']:.2f} left "
            f"(${allowance['anthropic']:.2f} each), GPT ${remaining['openai']:.2f} left (${allowance['openai']:.2f} each) -> "
            f"{claude} Claude agent(s), {gpt} GPT agent(s), referee {'yes' if referee else 'no'}, "
            f"about ${sum(cost.values()):.2f} per question")
    return Plan(claude, gpt, referee, cost, note)


def split(remaining: dict[str, float], main: float, mini: float, costs: dict[str, float]) -> tuple[Plan, Plan | None]:
    """Plans for (everything else, MiniBench). MiniBench pays little, so it only gets what the others leave.

    None for MiniBench: the month cannot even carry its plain forecasts next to those of the other competitions.
    """
    def without(questions: float, plan: Plan) -> dict[str, float]:
        return {p: v - questions * plan.cost[p] for p, v in remaining.items()}

    plain = fixed(0, 0, costs)
    if remaining["anthropic"] < (main + mini) * plain.cost["anthropic"]:
        return decide(remaining, main, costs), None
    first = decide(without(mini, plain), main, costs, MAIN_TARGET)
    second = decide(without(main, first), mini, costs, label="MiniBench pacing")
    return decide(without(mini, second), main, costs), second


def parse_fixed(raw: str) -> tuple[int, int] | None:
    """AGENT_TEAM: empty or 'auto' = paced, 'off' = none, 'C,G' = fixed numbers of Claude and GPT agents."""
    text = (raw or "").strip().lower()
    if text in ("", "auto"):
        return None
    if text == "off":
        return 0, 0
    try:
        claude, gpt = (int(part) for part in text.split(","))
    except ValueError as exc:
        raise ValueError("AGENT_TEAM must be auto, off or 'CLAUDE,GPT' such as 2,1") from exc
    if not (0 <= claude <= MAX_CLAUDE_AGENTS and 0 <= gpt <= MAX_GPT_AGENTS):
        raise ValueError(f"AGENT_TEAM allows at most {MAX_CLAUDE_AGENTS},{MAX_GPT_AGENTS}")
    return claude, gpt


def fixed(claude: int, gpt: int, costs: dict[str, float]) -> Plan:
    referee = claude > 0 and claude + gpt >= REFEREE_FROM
    cost = {"anthropic": costs["classic_claude"] + claude * costs["claude_agent"] + (costs["referee"] if referee else 0),
            "openai": costs["classic_gpt"] + gpt * costs["gpt_agent"]}
    return Plan(claude, gpt, referee, cost, f"Agent team fixed at {claude} Claude, {gpt} GPT")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
