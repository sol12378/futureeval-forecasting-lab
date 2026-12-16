"""Spend pacing: use up prepaid Claude credit on one API key before it expires.

Configured with one repository variable (no secrets, no balances read from the provider):

    CLAUDE_SPEND_PACE = "slot=1;usd=200;monthly=true"            # every month, by month end
    CLAUDE_SPEND_PACE = "slot=1,2;usd=377;monthly=true"          # both keys, usd = their total
    CLAUDE_SPEND_PACE = "slot=2;usd=168;from=2026-11-30T02:30Z;until=2026-12-04T15:00Z"  # one-off

- ``usd``   credit on key ``slot`` (per month, or left at time ``from``)
- ``monthly=true``: the window is each UTC calendar month, ending at 00:00 JST of the 1st
  (MONTH_END_MARGIN before the UTC month boundary), when the monthly credit is topped up
- ``until`` (one-off) when the credit expires (pace towards it; nothing is "saved" past it)
- ``per_day`` (optional) expected new questions per day besides the ones open now; by default
  it is measured from the ledger (submissions over the last QUESTION_RATE_DAYS days)

Every tournament run recomputes, from the public ledger:

    remaining = usd - Claude spend booked on that key since ``from``
    target    = remaining / (questions open now + per_day x days left)

and picks how many extra Claude research passes (0..MAX_EXTRA_PASSES) each question gets so
that the estimated Claude cost per question is close to ``target``. Over- and under-spending
correct themselves on the next run because ``remaining`` is re-measured each time. The normal
monthly budget guard (soft/hard ratios, run cap) still applies on top of this.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Mapping

from budget_guard import _iter_records, current_month, previous_month

PACE_ENV = "CLAUDE_SPEND_PACE"
PASSES_ENV = "CLAUDE_EXTRA_PASSES"
MAX_EXTRA_PASSES = 8
DEFAULT_PER_DAY = 5.0  # FutureEval opened ~4 questions/day in Nov 2026
MIN_PER_DAY = 2.0
QUESTION_RATE_DAYS = 14  # one full MiniBench cycle
MONTH_END_MARGIN = timedelta(hours=9)  # finish by 00:00 JST of the 1st
# Cost model ($ per question). Re-estimated from recent ledger records when available.
DEFAULT_BASE_COST = 0.90  # Claude, no extra pass (ledger 2026-11-23..29: $0.88)
DEFAULT_PASS_COST = 0.75  # one more Claude Opus web-search pass (claude_web costs ~$0.7)
DEFAULT_GPT_COST = 0.45
RUN_CAP_SHARE = 0.8  # plan a run to use at most 80% of RUN_COST_CAP_USD


@dataclass(frozen=True)
class PaceConfig:
    slot: int
    balance_usd: float
    start: datetime
    deadline: datetime
    per_day: float | None = DEFAULT_PER_DAY  # None: measure from the ledger
    monthly: bool = False
    also_slots: tuple[int, ...] = ()  # monthly only: more keys sharing the same total

    @property
    def slots(self) -> tuple[int, ...]:
        return (self.slot, *self.also_slots)

    def for_time(self, now: datetime) -> "PaceConfig":
        """A monthly config resolved to the window of the month containing ``now``."""
        if not self.monthly:
            return self
        start = now.astimezone(timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        next_month = (start + timedelta(days=32)).replace(day=1)
        return PaceConfig(self.slot, self.balance_usd, start, next_month - MONTH_END_MARGIN, self.per_day, True,
                          self.also_slots)


@dataclass(frozen=True)
class CostModel:
    base: float = DEFAULT_BASE_COST
    per_pass: float = DEFAULT_PASS_COST
    gpt: float = DEFAULT_GPT_COST

    def claude(self, passes: int) -> float:
        return self.base + passes * self.per_pass

    def total(self, passes: int) -> float:
        return self.claude(passes) + self.gpt


@dataclass(frozen=True)
class PaceDecision:
    passes: int
    active: bool
    remaining: float = 0.0
    hours_left: float = 0.0
    expected_questions: float = 0.0
    target_per_question: float = 0.0

    def note(self, cfg: PaceConfig | None, costs: CostModel) -> str:
        if not self.active:
            return f"Claude pacing inactive; extra Claude research passes per question: {self.passes}"
        return (
            f"Claude pacing (key {'+'.join(map(str, cfg.slots))}): ${self.remaining:.2f} left, {self.hours_left:.1f} h to expiry, "
            f"~{self.expected_questions:.1f} question(s) expected -> target ${self.target_per_question:.2f}/question; "
            f"extra Claude passes {self.passes} (est. ${costs.claude(self.passes):.2f}/question)"
        )


def parse_time(raw: str) -> datetime:
    value = datetime.fromisoformat(raw.strip())
    if value.tzinfo is None:
        raise ValueError("times must include a timezone, e.g. 2026-12-04T15:00Z")
    return value.astimezone(timezone.utc)


def pace_config(env: Mapping[str, str] | None = None) -> PaceConfig | None:
    e = os.environ if env is None else env
    raw = str(e.get(PACE_ENV, "") or "").strip()
    if not raw:
        return None
    fields: dict[str, str] = {}
    for part in raw.split(";"):
        if not part.strip():
            continue
        name, sep, value = part.partition("=")
        if not sep:
            raise ValueError(f"{PACE_ENV}: expected name=value, got {part.strip()!r}")
        fields[name.strip()] = value.strip()
    monthly_raw = fields.get("monthly", "false").lower()
    if monthly_raw not in ("true", "false"):
        raise ValueError(f"{PACE_ENV}: monthly must be true or false")
    monthly = monthly_raw == "true"
    needed = {"slot", "usd"} | (set() if monthly else {"from", "until"})
    allowed = {"slot", "usd", "per_day", "monthly"} | (set() if monthly else {"from", "until"})
    unknown, missing = fields.keys() - allowed, needed - fields.keys()
    if unknown or missing:
        raise ValueError(f"{PACE_ENV}: unknown {sorted(unknown)} / missing {sorted(missing)}")
    try:
        slots = tuple(int(part) for part in fields["slot"].split(","))
        usd = float(fields["usd"])
        per_day = float(fields["per_day"]) if "per_day" in fields else (None if monthly else DEFAULT_PER_DAY)
        if monthly:
            start = deadline = datetime(2000, 1, 1, tzinfo=timezone.utc)  # resolved per run by for_time()
        else:
            start, deadline = parse_time(fields["from"]), parse_time(fields["until"])
    except ValueError as exc:
        raise ValueError(f"{PACE_ENV}: {exc}") from exc
    if not slots or len(set(slots)) != len(slots) or any(slot not in (1, 2) for slot in slots):
        raise ValueError(f"{PACE_ENV}: slot must be 1, 2 or both (1,2)")
    if len(slots) > 1 and not monthly:
        raise ValueError(f"{PACE_ENV}: several slots need monthly=true")
    if not (math.isfinite(usd) and 0 < usd <= 10_000):
        raise ValueError(f"{PACE_ENV}: usd must be within 0..10000")
    if per_day is not None and not (math.isfinite(per_day) and 0 <= per_day <= 500):
        raise ValueError(f"{PACE_ENV}: per_day must be within 0..500")
    if not monthly and deadline <= start:
        raise ValueError(f"{PACE_ENV}: until must be after from")
    return PaceConfig(slots[0], usd, start, deadline, per_day, monthly, slots[1:])


def fixed_passes(env: Mapping[str, str] | None = None) -> int:
    """Extra Claude passes when pacing is off (CLAUDE_EXTRA_PASSES, default 0)."""
    e = os.environ if env is None else env
    raw = str(e.get(PASSES_ENV, "") or "").strip() or "0"
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{PASSES_ENV} must be an integer") from exc
    if not 0 <= value <= MAX_EXTRA_PASSES:
        raise ValueError(f"{PASSES_ENV} must be 0..{MAX_EXTRA_PASSES}")
    return value


def _months_between(start: datetime, end: datetime) -> list[str]:
    months, month = [], current_month(start)
    last = current_month(end)
    while month <= last:
        months.append(month)
        year, mon = (int(x) for x in month.split("-"))
        month = f"{year + 1}-01" if mon == 12 else f"{year}-{mon + 1:02d}"
    return months


def _finished(record: dict) -> datetime | None:
    try:
        return parse_time(str(record.get("finished_at", "")))
    except ValueError:
        return None


def spent_on_slot_since(ledger_dir: Path, provider: str, slot: int, since: datetime, now: datetime,
                        until: datetime | None = None) -> float:
    """Spend booked on one key slot by runs that finished in [since, until] (any month)."""
    total = 0.0
    for month in _months_between(since, now):
        for record in _iter_records(ledger_dir, month):
            finished = _finished(record)
            if finished is None or finished < since or (until is not None and finished > until):
                continue
            by_slot = record.get("cost_by_key_slot", {}).get(provider) or {"1": record["cost_usd"].get(provider, 0.0)}
            total += float(by_slot.get(str(slot), 0.0))
    return total


def expiring_spend_this_month(ledger_dir: Path, cfg: PaceConfig, provider: str, now: datetime) -> float:
    """Part of this month's spend on the paced key that the expiring credit paid for.

    The monthly budget guard should not count it against the key's regular monthly credit
    (the expiring grant is separate). Capped at the grant, so any excess still counts.
    Monthly pacing paces the regular monthly credit itself, so nothing is left out.
    """
    if cfg.monthly:
        return 0.0
    month_start = datetime.strptime(current_month(now), "%Y-%m").replace(tzinfo=timezone.utc)
    window = spent_on_slot_since(ledger_dir, provider, cfg.slot, cfg.start, now, until=cfg.deadline)
    earlier = 0.0
    if cfg.start < month_start:
        earlier = spent_on_slot_since(ledger_dir, provider, cfg.slot, cfg.start, now, until=month_start)
    return max(0.0, min(window - earlier, cfg.balance_usd - earlier))


def _record_passes(record: dict) -> int:
    pace = record.get("pace")
    passes = pace.get("passes") if isinstance(pace, dict) else 0
    if isinstance(passes, int) and not isinstance(passes, bool) and 0 <= passes <= MAX_EXTRA_PASSES:
        return passes
    return 0


def estimate_costs(ledger_dir: Path, now: datetime, days: int = 10) -> CostModel:
    """Per-question cost model from recent tournament runs that submitted questions."""
    since = now - timedelta(days=days)
    base_cost = base_n = gpt_cost = gpt_n = 0.0
    tiered: list[tuple[int, float, int]] = []
    month = current_month(now)
    for m in (previous_month(month), month):
        for record in _iter_records(ledger_dir, m):
            finished = _finished(record)
            if record.get("mode") != "tournament" or finished is None or finished < since:
                continue
            n = sum(1 for q in record.get("questions", []) if q.get("status") == "submitted")
            if n == 0:
                continue
            claude = float(record["cost_usd"].get("anthropic", 0.0))
            gpt_cost += float(record["cost_usd"].get("openai", 0.0))
            gpt_n += n
            passes = _record_passes(record)
            if passes == 0:
                base_cost += claude
                base_n += n
            else:
                tiered.append((passes, claude, n))
    base = base_cost / base_n if base_n else DEFAULT_BASE_COST
    per_pass = DEFAULT_PASS_COST
    if tiered:
        weight = sum(n for _p, _c, n in tiered)
        per_pass = sum(((c / n) - base) / p * n for p, c, n in tiered) / weight
    return CostModel(
        base=min(max(base, 0.2), 5.0),
        per_pass=min(max(per_pass, 0.25), 3.0),
        gpt=min(max(gpt_cost / gpt_n if gpt_n else DEFAULT_GPT_COST, 0.05), 5.0),
    )


def observed_per_day(ledger_dir: Path, now: datetime, days: int = QUESTION_RATE_DAYS) -> float:
    """Tournament questions submitted per day over the last ``days`` days (at least MIN_PER_DAY)."""
    since = now - timedelta(days=days)
    count = 0
    for month in _months_between(since, now):
        for record in _iter_records(ledger_dir, month):
            finished = _finished(record)
            if record.get("mode") == "tournament" and finished is not None and finished >= since:
                count += sum(1 for q in record.get("questions", []) if q.get("status") == "submitted")
    return max(count / days, MIN_PER_DAY)


def decide(cfg: PaceConfig, spent: float, n_now: int, now: datetime, costs: CostModel,
           per_day: float | None = None) -> PaceDecision:
    remaining = cfg.balance_usd - spent
    hours_left = (cfg.deadline - now).total_seconds() / 3600
    if hours_left <= 0 or remaining <= 0:
        return PaceDecision(0, False, remaining, max(hours_left, 0.0))
    rate = cfg.per_day if cfg.per_day is not None else (per_day if per_day is not None else DEFAULT_PER_DAY)
    expected = n_now + rate * hours_left / 24
    target = remaining / max(expected, 1.0)
    passes = round((target - costs.base) / costs.per_pass)
    passes = min(max(passes, 0), MAX_EXTRA_PASSES)
    # Never plan this run's questions beyond what is left on the expiring credit.
    while passes > 0 and n_now * costs.claude(passes) > remaining:
        passes -= 1
    return PaceDecision(passes, True, remaining, hours_left, expected, target)


def max_questions_per_run(run_cap: float, costs: CostModel, passes: int) -> int:
    return max(1, int(run_cap * RUN_CAP_SHARE // costs.total(passes)))
