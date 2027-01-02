"""Distribution of two-week market moves, calculated from price history (no LLM).

Market Pulse repeats a few question shapes: the return of one instrument minus that of another, the closing
level of a FRED rate or spread, and the highest VIX of the period. For those, past windows of the same length
say how far the quantity moves. Widths follow recent volatility (filtered historical simulation). On ten years
of history the 10-90% range held about 80% of outcomes, and it beat plain past windows on most series.
Anything else returns an empty text and the question is researched as usual.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone
from urllib.parse import unquote

import httpx
import numpy as np

from agent_tools import BROWSER_UA, TIMEOUT, Toolbox
from research_sources import fmt

LEVELS = (1, 2.5, 5, 10, 20, 40, 50, 60, 80, 90, 95, 97.5, 99)
DECAY = 0.97
MIN_WINDOWS = 150
YAHOO = re.compile(r"finance\.yahoo\.com/quote/([A-Za-z0-9^=.%\-]{1,24})")
FRED = re.compile(r"fred\.stlouisfed\.org/series/([A-Za-z0-9_]{2,40})")


def plan(text: str, criteria: str) -> tuple[str, tuple[str, ...]] | None:
    """Which calculation fits: ("difference", (A, B)), ("level", (series,)), ("maximum", ("^VIX",)) or none."""
    everything = f"{text}\n{criteria}"
    symbols = tuple(dict.fromkeys(unquote(s) for s in YAHOO.findall(criteria)))
    series = tuple(dict.fromkeys(FRED.findall(criteria)))
    if re.search(r"\bVIX\b", text) and re.search(r"\bmaximum\b|\bhighest\b", everything, re.I):
        return "maximum", ("^VIX",)
    if len(symbols) == 2 and re.search(r"\bdifference\b", criteria, re.I) and re.search(r"\breturns?\b", everything, re.I):
        return "difference", symbols
    if len(series) == 1 and not symbols and re.search(r"last available (daily )?value|final calendar day", criteria, re.I):
        return "level", series
    return None


def trading_days(closes: datetime, resolves: datetime) -> int:
    """Weekdays from the forecast deadline's date through the end of the period."""
    day, last, count = closes.date(), resolves.date(), 0
    while day <= last:
        count += day.weekday() < 5
        day += timedelta(days=1)
    return count


def simulate(daily: np.ndarray, forward: np.ndarray, days: int) -> np.ndarray:
    """Past `days`-long moves, each rescaled from the volatility of its time to (about) today's."""
    vol = np.empty(len(daily))
    state = float(np.mean(daily[:60] ** 2))
    for i, move in enumerate(daily):
        state = DECAY * state + (1 - DECAY) * move * move
        vol[i] = math.sqrt(state)
    starts = np.arange(61, len(forward))  # forward[s] begins at observation s; vol[s - 1] was known then
    if len(starts) < MIN_WINDOWS:
        raise ValueError("too little history")
    usual = math.sqrt(float(np.mean(daily[-750:] ** 2)))
    return (forward[starts] / vol[starts - 1])[-1500:] * math.sqrt(vol[-1] * usual)


async def _yahoo(client: httpx.AsyncClient, symbol: str, now: datetime) -> dict:
    """{date: (adjusted close, high)}, finished days only."""
    response = await client.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}", params={
        "period1": int((now - timedelta(days=3650)).timestamp()), "period2": int(now.timestamp()), "interval": "1d"})
    response.raise_for_status()
    result = response.json()["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    adjusted = (result["indicators"].get("adjclose") or [{}])[0].get("adjclose") or quote["close"]
    offset = int(result["meta"].get("gmtoffset") or 0)
    rows = {}
    for ts, close, high in zip(result["timestamp"], adjusted, quote["high"]):
        day = datetime.fromtimestamp(ts + offset, tz=timezone.utc).date()
        if close is not None and high is not None and close > 0 and day.weekday() < 5:
            rows[day] = (float(close), float(high))
    return rows


def _report(what: str, latest: str, sample: np.ndarray, days: int, unit: str) -> str:
    values = "; ".join(f"{p}%: {fmt(float(np.percentile(sample, p)))}" for p in LEVELS)
    return (f"{what}\nLatest data: {latest}\nCalculated distribution of the outcome over {days} trading days{unit}, from "
            f"{len(sample)} past windows: {values}\n"
            "In ten years of history the 10-90% range of this method held about 80% of outcomes. Use it as your starting "
            "distribution. Shift or widen it only for a specific scheduled event or for prices newer than the latest data; "
            "views about direction have rarely beaten it.")


async def describe(text: str, criteria: str, closes: datetime | None, resolves: datetime | None,
                   now: datetime | None = None) -> str:
    """The calculation as research text, or "" when the question has another shape."""
    found = plan(text or "", criteria or "")
    now = now or datetime.now(timezone.utc)
    if found is None or closes is None or resolves is None:
        return ""
    closes, resolves = (t if t.tzinfo else t.replace(tzinfo=timezone.utc) for t in (closes, resolves))
    days = trading_days(closes, resolves)
    if not 1 <= days <= 70:
        return ""
    kind, names = found
    if kind == "level":
        body = await Toolbox()._fred("series/observations", {"series_id": names[0].upper(), "sort_order": "desc", "limit": 2600})
        rows = [(o["date"], float(o["value"])) for o in reversed(body.get("observations", [])) if o["value"] != "."]
        values = np.array([v for _, v in rows])
        sample = values[-1] + simulate(np.diff(values), values[days:] - values[:-days], days)
        return _report(f"{names[0]} (FRED), value at the end of the period", ", ".join(f"{d} {fmt(v)}" for d, v in rows[-8:]),
                       sample, days, "")
    async with httpx.AsyncClient(timeout=TIMEOUT, headers=BROWSER_UA) as client:
        data = [await _yahoo(client, symbol, now) for symbol in names]
    if kind == "maximum":
        dates = sorted(data[0])
        close, high = (np.array([data[0][d][i] for d in dates]) for i in (0, 1))
        peaks = np.array([high[i + 1:i + 1 + days].max() for i in range(len(close) - days)])
        sample = close[-1] * (peaks / close[:-days])
        return _report("VIX, highest intraday value of the period",
                       ", ".join(f"{d} close {fmt(data[0][d][0])} high {fmt(data[0][d][1])}" for d in dates[-6:]), sample, days, "")
    dates = sorted(set(data[0]) & set(data[1]))
    a, b = (np.array([rows[d][0] for d in dates]) for rows in data)
    daily = 100 * (np.diff(a) / a[:-1] - np.diff(b) / b[:-1])
    forward = 100 * (a[days:] / a[:-days] - b[days:] / b[:-days])
    return _report(f"Return of {names[0]} minus return of {names[1]}",
                   ", ".join(f"{d} {names[0]} {fmt(data[0][d][0])} / {names[1]} {fmt(data[1][d][0])}" for d in dates[-4:]),
                   simulate(daily, forward, days), days, " (percentage points)")
