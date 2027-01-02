"""Finds the running FutureEval season, so a new season is forecast from its first question.

The library pins one season id. Metaculus' own tournament list is read as well, and every season that has
started and not closed is returned. If the list cannot be read, the pinned season is used as before.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

SEASON = re.compile(r"\b(spring|summer|fall|autumn|winter)\b", re.I)
SERIES = re.compile(r"futureeval|\baib\b|ai benchmark", re.I)
OTHER = re.compile(r"\bpros?\b|minibench|\bcup\b|market pulse|testing", re.I)
MARKET_PULSE = re.compile(r"market-pulse-\d\dq[1-4]")
ACX = re.compile(r"acx-?(20\d\d)", re.I)  # yearly ACX / Metaculus contest; 2027: bots are eligible for prizes
MARKET_PULSE_HOURS = 6.0  # 18 chances at one run every 20 minutes
ALARM_AFTER = timedelta(days=5)  # no running season this long after the last one closed: tell the owner


@dataclass(frozen=True)
class Season:
    id: int
    slug: str
    start: datetime | None
    close: datetime | None


def _time(value) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def parse(projects: list[dict]) -> list[Season]:
    found = []
    for p in projects:
        text = f"{p.get('slug') or ''} {p.get('name') or ''}".replace("-", " ")
        if p.get("id") and SEASON.search(text) and SERIES.search(text) and not OTHER.search(text):
            found.append(Season(int(p["id"]), str(p.get("slug") or ""), _time(p.get("start_date")), _time(p.get("close_date"))))
    return sorted(found, key=lambda s: s.id)


def parse_market_pulse(projects: list[dict]) -> list[Season]:
    """Quarterly Market Pulse tournaments: bots are eligible for prizes there as well."""
    return [Season(int(p["id"]), str(p["slug"]), _time(p.get("start_date")), _time(p.get("close_date")))
            for p in projects if p.get("id") and MARKET_PULSE.fullmatch(str(p.get("slug") or ""))]


def _projects(client) -> list[dict]:
    import requests

    client._sleep_between_requests()
    response = requests.get(f"{client.base_url}/projects/tournaments/", timeout=30, **client._get_auth_headers())
    response.raise_for_status()
    data = response.json()
    return data if isinstance(data, list) else data.get("results") or []


def fetch(client) -> list[Season]:
    return parse(_projects(client))


def market_pulse(client, now: datetime | None = None) -> tuple[list[int], str]:
    """Ids of the running Market Pulse tournaments and a note for the log."""
    now = now or datetime.now(timezone.utc)
    try:
        found = parse_market_pulse(_projects(client))
    except Exception as exc:  # noqa: BLE001 - tried again 20 minutes later
        return [], f"Market Pulse list unavailable ({type(exc).__name__})"
    live = [s for s in found if s.start and s.close and s.start <= now <= s.close]
    return [s.id for s in live], f"Market Pulse running: {', '.join(f'{s.slug} ({s.id})' for s in live) or 'none'}"


def parse_acx(projects: list[dict], year: int) -> list[Season]:
    """This year's contest. Only forecasts made in its first two weeks or so count, so it is forecast as soon as it opens."""
    return [Season(int(p["id"]), str(p["slug"]), _time(p.get("start_date")), _time(p.get("close_date"))) for p in projects
            if p.get("id") and (m := ACX.fullmatch(str(p.get("slug") or ""))) and int(m[1]) == year]


def acx(client, now: datetime | None = None) -> tuple[list[int], str]:
    now = now or datetime.now(timezone.utc)
    try:
        found = parse_acx(_projects(client), now.year)
    except Exception as exc:  # noqa: BLE001 - tried again 20 minutes later
        return [], f"ACX contest list unavailable ({type(exc).__name__})"
    live = [s for s in found if (s.start is None or s.start <= now) and (s.close is None or now <= s.close)]
    return [s.id for s in live], f"ACX contest running: {', '.join(f'{s.slug} ({s.id})' for s in live) or 'none'}"


def windows(client, labels: list[str]) -> list[tuple[str, datetime | None, datetime | None]]:
    """(label, start, close) of every competition we enter, for estimating the questions still to come this month."""
    try:
        projects = _projects(client)
    except Exception:  # noqa: BLE001 - assume the current ones run all month
        return [(label, None, None) for label in sorted(set(labels))]
    found = [("FutureEval", s.start, s.close) for s in parse(projects)] + [("Market Pulse", s.start, s.close) for s in parse_market_pulse(projects)]
    allowed = set(labels) | {"FutureEval"}
    return [w for w in found if w[0] in allowed and w[2] is not None] + ([("MiniBench", None, None)] if "MiniBench" in labels else [])


def due(question, now: datetime, hours: float = MARKET_PULSE_HOURS) -> bool:
    """Market Pulse scores only the forecast standing when a question closes, so forecast in the last hours."""
    closes = getattr(question, "close_time", None)
    if closes is None:
        return True
    closes = closes if closes.tzinfo else closes.replace(tzinfo=timezone.utc)
    return now < closes <= now + timedelta(hours=hours)


def running(client, now: datetime | None = None) -> tuple[list[int], str, bool]:
    """Season ids to forecast, a note for the log, and whether the owner should be alarmed."""
    now, pinned = now or datetime.now(timezone.utc), client.CURRENT_AI_COMPETITION_ID
    try:
        seasons = fetch(client)
    except Exception as exc:  # noqa: BLE001 - the pinned season keeps working
        return [pinned], f"Season list unavailable ({type(exc).__name__}); using {pinned}", False
    live = [s for s in seasons if (s.start is None or s.start <= now) and s.close is not None and s.close >= now]
    last = max((s.close for s in seasons if s.close), default=None)
    ids = sorted({s.id for s in live} | {pinned})
    note = f"FutureEval seasons running: {', '.join(f'{s.slug} ({s.id})' for s in live) or 'none'}"
    upcoming = [s for s in seasons if s.start is not None and s.start > now]
    if not live and upcoming:
        note += f"; next: {upcoming[0].slug} from {upcoming[0].start:%Y-%m-%d}"
    return ids, note, not live and not upcoming and last is not None and now - last > ALARM_AFTER
