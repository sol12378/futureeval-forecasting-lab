"""Find prediction markets on the same event as a question (Polymarket, Kalshi, Manifold; no keys).

Searching with the whole question text returned unrelated markets for almost every past question, so:
1. a cheap LLM writes a few short searches,
2. candidates are collected (Polymarket and Manifold search, Kalshi's public list of series),
3. the LLM keeps only those on the same event or quantity,
4. their current prices are listed, all thresholds of one event together.

Why it matters: on 522 settled public questions, no cheap-model forecast or blend beat the price of a market on
exactly the same question. Questions without such a market gain nothing from this. `asof` replays the search with the prices of a past moment (backtests only).
"""
from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timedelta, timezone
from typing import Awaitable, Callable

import httpx

POLY, CLOB = "https://gamma-api.polymarket.com", "https://clob.polymarket.com"
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
MANIFOLD = "https://api.manifold.markets/v0"
AGENT = "futureeval-forecasting-lab (open-source Metaculus bot)"
MAX_EVENTS, MAX_MARKETS = 4, 14
STOP = set("the a an of in on by will be is as at to for and or what which who how many much when from with its it than more "
           "before after during have has do does did any this that".split())

QUERY_PROMPT = """Question: {question}
Resolution criteria: {criteria}

Prediction markets (Polymarket, Kalshi) may have a market on the same event or quantity. Write 4 different short searches of
2 to 4 words each that would match the TITLE of such a market. The first two name this case (for example "Fed dissent",
"Patriots Vikings", "Bitcoin price December"), the last two name the kind of market, as a recurring series would be called
("FOMC dissent count", "professional football game", "Bitcoin price above"). No years, no filler words.
Reply with JSON only: {{"searches": ["...", "...", "...", "..."]}}"""

PICK_PROMPT = """Question: {question}
Resolution criteria: {criteria}

Candidate prediction markets:
{candidates}

Which of them are about the SAME event or the SAME quantity as the question, so that their prices say something direct about
its answer? A different threshold, or a date close to the question's, is fine. Reject markets that only share a topic, company,
team, country or person (what a company will say, its headcount, a season total when one game is asked). Most lists contain
none, and an empty list is a good answer. Reply with JSON only, best first, at most {limit}: {{"ids": ["..."]}}"""

HEADER = (
    "Prediction markets on the same event or quantity (found by search; compare dates, thresholds and rules with this question). "
    "Markets are hard to beat: in our tests on settled questions, AI forecasts did not do better than the price of a market on "
    "exactly the same question. If one matches exactly, start from its price and leave it only for concrete newer evidence. If thresholds "
    "differ, read the prices together as a probability distribution. Ignore prices with tiny volume or a wide bid-ask gap.")


def words(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in STOP and len(w) > 1}


def _json_list(text: str, key: str) -> list[str]:
    match = re.search(r"\{.*\}", text or "", re.S)
    try:
        values = json.loads(match.group(0))[key] if match else []
    except (ValueError, KeyError, TypeError):
        return []
    return [str(v) for v in values if str(v).strip()] if isinstance(values, list) else []


def _when(text) -> datetime | None:
    try:
        value = datetime.fromisoformat(str(text).replace("Z", "+00:00").replace(" ", "T"))
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class _Web:
    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client, self.gate = client, asyncio.Semaphore(6)

    async def get(self, url: str, **params):
        """JSON, or None on any failure: one broken site must not hide the others."""
        async with self.gate:
            for attempt in range(3):
                try:
                    response = await self.client.get(url, params={k: v for k, v in params.items() if v is not None})
                    if response.status_code == 429:
                        await asyncio.sleep(2 * (attempt + 1))
                        continue
                    return response.json() if response.status_code == 200 else None
                except (httpx.HTTPError, ValueError):
                    continue
        return None


_series_cache: list[dict] = []


async def _kalshi_series(web: _Web) -> list[dict]:
    if not _series_cache:
        data = await web.get(f"{KALSHI}/series")
        _series_cache.extend({"ticker": s["ticker"], "title": s.get("title") or ""} for s in (data or {}).get("series") or [])
    return _series_cache


def rank_series(series: list[dict], searches: list[str], limit: int = 25) -> list[dict]:
    """Series whose titles share the most (and the rarest) words with the searches."""
    titles = [words(s["title"]) for s in series]
    count: dict[str, int] = {}
    for t in titles:
        for w in t:
            count[w] = count.get(w, 0) + 1
    wanted = set().union(*(words(q) for q in searches)) if searches else set()
    scored = []
    for s, t in zip(series, titles):
        shared = t & wanted
        if shared:
            scored.append((sum(1 / (1 + count[w]) ** 0.5 for w in shared) * len(shared) / len(t) ** 0.5, s))
    return [s for _, s in sorted(scored, key=lambda x: -x[0])[:limit]]


async def _poly_candidates(web: _Web, searches: list[str], asof: datetime | None) -> list[dict]:
    states = ["active"] if asof is None else ["active", "resolved"]
    found = await asyncio.gather(*(web.get(f"{POLY}/public-search", q=q, limit_per_type=8 if asof is None else 25, events_status=s,
                                           **({"sort": "endDate", "ascending": "false"} if s == "resolved" else {}))
                                   for q in searches for s in states))
    events = {}
    for data in found:
        for e in (data or {}).get("events") or []:
            start, end = _when(e.get("startDate")), _when(e.get("endDate"))
            if asof and not (start and end and start < asof < end + timedelta(days=2)):
                continue
            events.setdefault(str(e.get("id") or e.get("title")), e)
    return list(events.values())


async def _poly_lines(web: _Web, event: dict, asof: datetime | None) -> list[str]:
    markets = [m for m in event.get("markets") or [] if asof or not m.get("closed")]
    markets = sorted(markets, key=lambda m: -float(m.get("volume") or 0))[:MAX_MARKETS]

    async def line(m: dict) -> str | None:
        try:
            names, prices = json.loads(m.get("outcomes") or "[]"), [float(p) for p in json.loads(m.get("outcomePrices") or "[]")]
            if asof:
                token = json.loads(m.get("clobTokenIds") or "[]")[0]
                end = int(asof.timestamp())
                history = ((await web.get(f"{CLOB}/prices-history", market=token, startTs=end - 3 * 86400, endTs=end, fidelity=60)) or {}).get("history")
                past = [h["p"] for h in history or [] if h["t"] <= end]
                if not past:
                    return None
                prices = [float(past[-1]), 1 - float(past[-1])]
        except (ValueError, TypeError, IndexError, KeyError):
            return None
        if not names or len(names) != len(prices):
            return None
        volume = "" if asof else f"; volume ${float(m.get('volume') or 0):,.0f}"
        if not asof and m.get("bestAsk") is not None and m.get("bestBid") is not None:
            volume = f" (bid {float(m['bestBid']):.0%}, ask {float(m['bestAsk']):.0%})" + volume
        return (f"- Polymarket: \"{m.get('question') or event.get('title')}\" -> "
                + ", ".join(f"{n} {p:.1%}" for n, p in zip(names, prices)) + f"{volume}; ends {str(m.get('endDate') or '')[:10]}")

    lines = [x for x in await asyncio.gather(*(line(m) for m in markets)) if x]
    rules = re.sub(r"\s+", " ", str(event.get("description") or ""))[:400]
    return sorted(lines) + ([f"  (rules: {rules})"] if lines and rules else [])


async def _kalshi_lines(web: _Web, series: dict, question: str, closes: datetime | None, asof: datetime | None) -> list[str]:
    data = await web.get(f"{KALSHI}/markets", series_ticker=series["ticker"], limit=1000,
                         **({"min_close_ts": int(asof.timestamp())} if asof else {"status": "open"}))
    events: dict[str, list[dict]] = {}
    for m in (data or {}).get("markets") or []:
        opened = _when(m.get("open_time"))
        if asof and not (opened and opened < asof):
            continue
        events.setdefault(m["event_ticker"], []).append(m)
    if not events:
        return []
    target, wanted = closes or asof or datetime.now(timezone.utc), words(question)

    def rank(ms: list[dict]):
        due = _when(ms[0].get("expected_expiration_time") or ms[0].get("close_time")) or target
        text = " ".join([ms[0].get("title") or "", *(m.get("yes_sub_title") or "" for m in ms[:4])])
        return (-len(words(text) & wanted), abs((due - target).total_seconds()))

    chosen = min(events.values(), key=rank)
    chosen = sorted(chosen, key=lambda m: -float(m.get("volume_fp") or 0))[:MAX_MARKETS]

    async def line(m: dict) -> str | None:
        try:
            if asof:
                end = int(asof.timestamp())
                data = await web.get(f"{KALSHI}/series/{series['ticker']}/markets/{m['ticker']}/candlesticks",
                                     start_ts=end - 3 * 86400, end_ts=end, period_interval=60)
                last = ((data or {}).get("candlesticks") or [])[-1]
                bid, ask = float(last["yes_bid"]["close_dollars"]), float(last["yes_ask"]["close_dollars"])
            else:
                bid, ask = float(m["yes_bid_dollars"]), float(m["yes_ask_dollars"])
        except (ValueError, TypeError, IndexError, KeyError):
            return None
        volume = "" if asof else f"; volume {float(m.get('volume_fp') or 0):,.0f}"
        due = str(m.get("expected_expiration_time") or m.get("close_time") or "")[:10]
        return (f"- Kalshi: \"{m.get('title')}\" [{m.get('yes_sub_title') or 'Yes'}] -> Yes {(bid + ask) / 2:.1%} "
                f"(bid {bid:.0%}, ask {ask:.0%}){volume}; settles about {due}")

    lines = [x for x in await asyncio.gather(*(line(m) for m in chosen)) if x]
    rules = re.sub(r"\s+", " ", str(chosen[0].get("rules_primary") or ""))[:400]
    return sorted(lines) + ([f"  (rules of the first: {rules})"] if lines and rules else [])


def _manifold_line(m: dict) -> str:
    return (f"- Manifold (play money): \"{m.get('question', '')}\" -> {float(m['probability']):.0%}; "
            f"traders {m.get('uniqueBettorCount', '?')}")


async def find(question: str, criteria: str, closes: datetime | None, llm: Callable[[str], Awaitable[str]],
               asof: datetime | None = None, transport: httpx.AsyncBaseTransport | None = None) -> str:
    question, criteria = re.sub(r"\s+", " ", question or "")[:500], re.sub(r"\s+", " ", criteria or "")[:900]
    searches = _json_list(await llm(QUERY_PROMPT.format(question=question, criteria=criteria)), "searches")[:5]
    if not searches:
        return ""
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0), headers={"User-Agent": AGENT}, transport=transport) as client:
        web = _Web(client)
        poly, series, *mani = await asyncio.gather(
            _poly_candidates(web, searches, asof), _kalshi_series(web),
            *(web.get(f"{MANIFOLD}/search-markets", term=q, limit=4, filter="open", sort="score")
              for q in (searches if asof is None else [])))
        table: dict[str, tuple[str, Callable[[], Awaitable[list[str]]]]] = {}
        for i, e in enumerate(poly[:30], 1):
            table[f"P{i}"] = (f"{e.get('title')} (ends {str(e.get('endDate') or '')[:10]})", lambda e=e: _poly_lines(web, e, asof))
        for i, s in enumerate(rank_series(series, searches), 1):
            table[f"K{i}"] = (f"{s['title']} (recurring series {s['ticker']})",
                              lambda s=s: _kalshi_lines(web, s, question, closes, asof))
        seen = {}
        for m in (m for found in mani for m in found or [] if not m.get("isResolved") and m.get("probability") is not None):
            seen.setdefault(m.get("id") or m.get("question"), m)
        for i, m in enumerate(list(seen.values())[:12], 1):
            async def one(m=m):
                return [_manifold_line(m)]
            table[f"M{i}"] = (str(m.get("question")), one)
        if not table:
            return ""
        listing = "\n".join(f"{key}: {title}" for key, (title, _) in table.items())
        picked = _json_list(await llm(PICK_PROMPT.format(question=question, criteria=criteria, candidates=listing, limit=MAX_EVENTS)), "ids")
        blocks = await asyncio.gather(*(table[k][1]() for k in dict.fromkeys(picked[:MAX_EVENTS]) if k in table))
    lines = [x for block in blocks for x in block]
    return HEADER + "\n" + "\n".join(lines) if lines else ""
