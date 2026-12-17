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


def fetch(client) -> list[Season]:
    import requests

    client._sleep_between_requests()
    response = requests.get(f"{client.base_url}/projects/tournaments/", timeout=30, **client._get_auth_headers())
    response.raise_for_status()
    data = response.json()
    return parse(data if isinstance(data, list) else data.get("results") or [])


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
    return ids, note, not live and last is not None and now - last > ALARM_AFTER
