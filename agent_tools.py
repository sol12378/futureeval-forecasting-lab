"""Read-only data tools the forecasting agents call themselves (official data, time series, pages).

Every tool honours ``asof``. Live, asof is None and the newest data is returned. In a backtest it
is the moment the original forecast was made, and the limit is enforced here in code (not by the
prompt): only observations, data vintages, page snapshots and revisions that already existed then
are returned. Anything that cannot be dated is refused, so outcomes cannot leak in.

No tool runs model-written code; ``calc`` evaluates plain arithmetic only.
"""
from __future__ import annotations

import ast
import asyncio
import json
import math
import operator
import re
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlparse

import httpx

from research_sources import SourceError, _key, _resolve_public, fetch_page, fmt, html_to_text

TIMEOUT = httpx.Timeout(45.0, connect=15.0)
UA = {"User-Agent": "futureeval-forecasting-lab (open-source Metaculus bot)"}
BROWSER_UA = {"User-Agent": "Mozilla/5.0 (compatible; futureeval-forecasting-lab)"}
MAX_OUT = 9000
FEDERAL_HOLIDAYS = {(10, 12), (11, 11), (11, 26), (12, 25), (1, 1)}  # season 2026-27
ARCHIVE_GATE = asyncio.Semaphore(4)  # the Internet Archive drops clients that open many connections
FISCAL_BASE = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/"

TOOL_SPECS = [
    {"name": "price_history",
     "description": "Daily closing prices from Yahoo Finance (stocks, ETFs, indices, FX, futures, crypto), e.g. AAPL, "
                    "^GSPC, EURUSD=X, CL=F, BTC-USD, RELIANCE.NS. Returns recent closes and the historical "
                    "distribution of moves over `horizon_days` calendar days applied to the latest price.",
     "parameters": {"type": "object", "properties": {
         "symbol": {"type": "string"},
         "horizon_days": {"type": "integer", "description": "Calendar days from now to the date that decides the question"}},
         "required": ["symbol", "horizon_days"], "additionalProperties": False}},
    {"name": "fred_search",
     "description": "Find FRED series ids (US and international macro, rates, spreads, prices, claims...).",
     "parameters": {"type": "object", "properties": {"text": {"type": "string"}},
                    "required": ["text"], "additionalProperties": False}},
    {"name": "fred_series",
     "description": "Recent observations of one FRED series plus the distribution of its changes over "
                    "`steps_ahead` observations.",
     "parameters": {"type": "object", "properties": {
         "series_id": {"type": "string"}, "steps_ahead": {"type": "integer"}},
         "required": ["series_id", "steps_ahead"], "additionalProperties": False}},
    {"name": "treasury_fiscal_data",
     "description": "US Treasury Fiscal Data API. Example endpoints: v1/accounting/dts/deposits_withdrawals_operating_cash "
                    "(Daily Treasury Statement), v1/accounting/mts/mts_table_1 (monthly receipts, outlays, deficit), "
                    "v1/accounting/mts/mts_table_5, v1/accounting/mts/mts_table_9, v2/accounting/od/debt_to_penny. "
                    "`filter` uses the API syntax, e.g. record_date:gte:2026-11-01,transaction_type:eq:Deposits. "
                    "`fields` is a comma list; ask for few fields. Sorted newest first.",
     "parameters": {"type": "object", "properties": {
         "endpoint": {"type": "string"}, "fields": {"type": "string"}, "filter": {"type": "string"},
         "rows": {"type": "integer", "description": "1-200"}},
         "required": ["endpoint", "fields", "filter", "rows"], "additionalProperties": False}},
    {"name": "wikipedia",
     "description": "Text of an English Wikipedia article (good for schedules, standings, lists, histories). "
                    "`find`: words to locate; returns the passages around them. Empty string returns the start.",
     "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "find": {"type": "string"}},
                    "required": ["title", "find"], "additionalProperties": False}},
    {"name": "open_page",
     "description": "Read a public web page or text/JSON/CSV file by URL (resolution sources, official releases, "
                    "data files, APIs). `find`: words to locate; returns the passages around them. Empty string returns "
                    "the start; TAIL returns the end (newest rows of most data files).",
     "parameters": {"type": "object", "properties": {"url": {"type": "string"}, "find": {"type": "string"}},
                    "required": ["url", "find"], "additionalProperties": False}},
    {"name": "earthquakes",
     "description": "USGS count and list of earthquakes in a past period, for base rates.",
     "parameters": {"type": "object", "properties": {
         "start": {"type": "string", "description": "YYYY-MM-DD"}, "end": {"type": "string", "description": "YYYY-MM-DD"},
         "min_magnitude": {"type": "number"}},
         "required": ["start", "end", "min_magnitude"], "additionalProperties": False}},
    {"name": "calc",
     "description": "Evaluate arithmetic, e.g. '94.2 + 21.5 + 104' or 'normcdf((400-365)/22)'. Functions: sqrt, log, exp, "
                    "min, max, abs, normcdf(z), norminv(p), poisson_cdf(k, mean), binom_cdf(k, n, p).",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                    "required": ["expression"], "additionalProperties": False}},
]


# ------------------------------------------------------------------ arithmetic
def _normcdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2))


def _norminv(p: float) -> float:
    from statistics import NormalDist

    return NormalDist().inv_cdf(p)


def _poisson_cdf(k: float, mean: float) -> float:
    if not 0 <= mean <= 700 or k > 5000:
        raise ValueError("poisson_cdf: mean must be 0..700")
    term = total = math.exp(-mean)
    for i in range(1, int(k) + 1):
        term *= mean / i
        total += term
    return min(total, 1.0) if k >= 0 else 0.0


def _binom_cdf(k: float, n: float, p: float) -> float:
    if not (0 <= n <= 2000 and 0 <= p <= 1):
        raise ValueError("binom_cdf: n must be 0..2000")
    return sum(math.comb(int(n), i) * p**i * (1 - p) ** (int(n) - i) for i in range(0, min(int(k), int(n)) + 1))


_FUNCS = {"sqrt": math.sqrt, "log": math.log, "exp": math.exp, "min": min, "max": max, "abs": abs,
          "normcdf": _normcdf, "norminv": _norminv, "poisson_cdf": _poisson_cdf, "binom_cdf": _binom_cdf}
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(expression: str) -> float:
    """Arithmetic only: walks the syntax tree, so no names, attributes or code can run."""
    if len(expression) > 600:
        raise ValueError("expression too long")

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.BinOp):
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(right) > 100 or abs(left) > 1e6:
                    raise ValueError("power too large")
                return left**right
            if type(node.op) in _OPS:
                return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS
                and not node.keywords and len(node.args) <= 20):
            return _FUNCS[node.func.id](*[walk(a) for a in node.args])
        raise ValueError("only numbers, + - * / **, and the listed functions are allowed")

    value = walk(ast.parse(expression.replace("^", "**").strip(), mode="eval"))
    if isinstance(value, complex) or not math.isfinite(value):
        raise ValueError("result is not a finite number")
    return value


# ------------------------------------------------------------------ helpers
def passages(text: str, find: str, limit: int = MAX_OUT) -> str:
    """The parts of a long text around the searched words (or its start)."""
    text = text.strip()
    if find == "TAIL":
        return text[-limit:]
    words = [w for w in re.findall(r"[\w.%$-]{3,}", (find or "").lower())][:8]
    if not words or len(text) <= limit:
        return text[:limit]
    low, size = text.lower(), 900
    scored = []
    for start in range(0, len(text), size):
        block = low[start:start + size]
        hits = sum(1 for w in words if w in block)
        if hits:
            scored.append((-hits, start))
    if not scored:
        return f"(none of {words} found; start of the text follows)\n" + text[: limit // 2]
    chosen = sorted(start for _, start in sorted(scored)[: limit // (size + 10)])
    return "\n[...]\n".join(text[s:s + size] for s in chosen)


def change_table(values: list[float], steps: int, relative: bool) -> str:
    """Empirical quantiles of the change over ``steps`` observations, applied to the last value."""
    steps = max(1, min(int(steps), 250))
    if relative and min(values) > 0:
        changes = [b / a for a, b in zip(values, values[steps:])]
        applied = [(c, values[-1] * c) for c in changes]
    else:
        changes = [b - a for a, b in zip(values, values[steps:])]
        applied = [(c, values[-1] + c) for c in changes]
    if len(applied) < 20:
        return "Too little history for a change distribution."
    applied.sort()
    out = []
    for p in (1, 5, 10, 25, 50, 75, 90, 95, 99):
        _, level = applied[min(len(applied) - 1, int(p / 100 * len(applied)))]
        out.append(f"{p}%: {fmt(level)}")
    return (f"Past changes over {steps} observations (n={len(applied)}, overlapping) applied to the last value -> "
            + "; ".join(out))


def newest_public_record(endpoint: str, now: datetime) -> date:
    """Newest record_date of a Fiscal Data table that was certainly public at ``now`` (backtests only)."""
    if "/mts/" in endpoint:
        return (now - timedelta(days=16)).date()  # published on the 8th business day of the next month
    if "/dts/" in endpoint or endpoint.endswith("debt_to_penny"):
        # Published at 4 pm ET on the next business day: 22:00 UTC, one more day for a federal holiday.
        day = now.date()
        while True:
            day -= timedelta(days=1)
            release = day + timedelta(days=1)
            while release.weekday() >= 5 or (release.month, release.day) in FEDERAL_HOLIDAYS:
                release += timedelta(days=1)
            if datetime(release.year, release.month, release.day, 22, tzinfo=timezone.utc) <= now:
                return day
    return (now - timedelta(days=45)).date()


class Toolbox:
    def __init__(self, asof: datetime | None = None, enabled: bool = True) -> None:
        self.enabled = enabled  # False: the agent only reasons over the research (ablation)
        self.asof = asof.astimezone(timezone.utc) if asof else None
        self.calls: list[dict] = []
        self._cache: dict[str, str] = {}

    @property
    def now(self) -> datetime:
        return self.asof or datetime.now(timezone.utc)

    @property
    def last_full_day(self) -> date:
        """Newest day whose daily value was final at ``now`` (backtest: strictly before asof)."""
        return (self.now - timedelta(days=1)).date() if self.asof else self.now.date()

    async def call(self, name: str, args: dict) -> str:
        key = name + json.dumps(args, sort_keys=True)
        if key in self._cache:
            return self._cache[key]
        handler = {name: getattr(self, "t_" + name) for name in (*(spec["name"] for spec in TOOL_SPECS), "series_stats")}.get(name)
        ok = False
        if handler is None:
            result = f"Unknown tool {name}"
        else:
            try:
                result = await asyncio.wait_for(handler(**args), 150 if self.asof else 90)
                ok = True
            except (SourceError, ValueError, TypeError, ZeroDivisionError, OverflowError, KeyError) as exc:
                result = f"Tool error: {type(exc).__name__}: {str(exc)[:200]}"
            except (httpx.HTTPError, asyncio.TimeoutError) as exc:  # the message may hold a URL with a key
                result = f"Tool error: {type(exc).__name__}"
            except Exception as exc:  # noqa: BLE001 - a broken source must not stop the forecast
                result = f"Tool error: {type(exc).__name__}"
        result = result[: MAX_OUT + 500]
        self.calls.append({"tool": name, "args": args, "ok": ok, "chars": len(result)})
        if ok:
            self._cache[key] = result
        return result

    async def _json(self, url: str, params: dict, name: str, headers: dict = UA):
        async with httpx.AsyncClient(timeout=TIMEOUT, headers=headers) as client:
            resp = await client.get(url, params=params)
            for wait in (3, 8):
                if resp.status_code != 429:
                    break
                await asyncio.sleep(wait)
                resp = await client.get(url, params=params)
        if resp.status_code >= 400:
            raise SourceError(f"{name} HTTP {resp.status_code}")
        return resp.json()

    async def t_series_stats(self, values: list[float], steps_ahead: int, relative: bool) -> str:
        numbers = [float(v) for v in values]
        if not 8 <= len(numbers) <= 500 or not all(map(math.isfinite, numbers)):
            raise ValueError("need 8 to 500 finite numbers, oldest first")
        return change_table(numbers, steps_ahead, relative)

    async def t_calc(self, expression: str) -> str:
        return f"{calc(expression):.10g}"

    async def t_price_history(self, symbol: str, horizon_days: int) -> str:
        if not re.fullmatch(r"[A-Za-z0-9^=.\-&]{1,24}", symbol):
            raise ValueError("invalid symbol")
        last = self.last_full_day
        end = datetime(last.year, last.month, last.day, tzinfo=timezone.utc) + timedelta(days=1)
        body = await self._json(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}", {
            "period1": int((end - timedelta(days=1100)).timestamp()), "period2": int(end.timestamp()),
            "interval": "1d"}, "Yahoo", BROWSER_UA)
        result = (body.get("chart", {}).get("result") or [None])[0]
        if not result or not result.get("timestamp"):
            raise ValueError("no data for this symbol")
        offset = int(result["meta"].get("gmtoffset") or 0)
        closes = result["indicators"]["quote"][0]["close"]
        rows = []
        for ts, close in zip(result["timestamp"], closes):
            day = datetime.fromtimestamp(ts + offset, tz=timezone.utc).date()
            if close is not None and day <= last:
                rows.append((day.isoformat(), float(close)))
        if len(rows) < 2:
            raise ValueError("no data for this symbol")
        per_day = len(rows) / max((date.fromisoformat(rows[-1][0]) - date.fromisoformat(rows[0][0])).days, 1)
        steps = max(1, round(horizon_days * per_day))
        values = [v for _, v in rows]
        recent = ", ".join(f"{d} {fmt(v)}" for d, v in rows[-12:])
        year = values[-round(365 * per_day):]
        return (f"{symbol} ({result['meta'].get('currency')}) daily closes, newest last: {recent}\n"
                f"12-month range {fmt(min(year))}..{fmt(max(year))}\n"
                f"All history: {change_table(values, steps, True)}\n"
                f"Last 120 days only: {change_table(values[-120:], steps, True)}")

    async def _fred(self, path: str, params: dict):
        key = _key("FRED_API_KEY")
        if not key:
            raise ValueError("FRED is not configured")
        if self.asof:  # ALFRED vintages: the series exactly as published the day before asof
            day = self.last_full_day.isoformat()
            params = {**params, "realtime_start": day, "realtime_end": day}
        return await self._json(f"https://api.stlouisfed.org/fred/{path}",
                                {**params, "api_key": key, "file_type": "json"}, "FRED")

    async def t_fred_search(self, text: str) -> str:
        body = await self._fred("series/search", {"search_text": text[:100], "limit": 8, "order_by": "popularity",
                                                  "sort_order": "desc"})
        rows = body.get("seriess", [])
        return "\n".join(f"{s['id']}: {s['title']} ({s['units_short']}, {s['frequency_short']}, "
                         f"to {s['observation_end']})" for s in rows) or "No series found."

    async def t_fred_series(self, series_id: str, steps_ahead: int) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_]{1,40}", series_id):
            raise ValueError("invalid series id")
        body = await self._fred("series/observations", {"series_id": series_id.upper(), "sort_order": "desc",
                                                        "limit": 800})
        rows = [(o["date"], float(o["value"])) for o in reversed(body.get("observations", [])) if o["value"] != "."]
        if not rows:
            raise ValueError("no observations")
        values = [v for _, v in rows]
        return (f"{series_id}, newest last: " + ", ".join(f"{d} {fmt(v)}" for d, v in rows[-24:]) + "\n"
                + change_table(values, steps_ahead, False))

    async def t_treasury_fiscal_data(self, endpoint: str, fields: str, filter: str, rows: int) -> str:
        endpoint = endpoint.strip().strip("/")
        if not re.fullmatch(r"v[12]/[a-z0-9_/]{3,80}", endpoint):
            raise ValueError("invalid endpoint")
        conditions = [filter.strip().strip(",")] if filter.strip() else []
        cutoff = None
        if self.asof:
            cutoff = newest_public_record("/" + endpoint, self.now).isoformat()
            conditions.append(f"record_date:lte:{cutoff}")
            if "record_date" not in fields:
                fields = "record_date," + fields
        params = {"fields": fields, "filter": ",".join(conditions), "sort": "-record_date",
                  "page[size]": max(1, min(int(rows), 200))}
        body = await self._json(FISCAL_BASE + endpoint, {k: v for k, v in params.items() if v}, "Fiscal Data")
        data = body.get("data") or []
        if cutoff:
            data = [r for r in data if str(r.get("record_date", "9999")) <= cutoff]
        if not data:
            return "No rows."
        names = list(data[0])
        return ("|".join(names) + "\n" + "\n".join("|".join(str(r.get(n)) for n in names) for r in data))[:MAX_OUT]

    async def t_wikipedia(self, title: str, find: str) -> str:
        body = await self._json("https://en.wikipedia.org/w/api.php", {
            "action": "query", "prop": "revisions", "titles": title, "redirects": 1, "rvlimit": 1,
            "rvstart": self.now.strftime("%Y-%m-%dT%H:%M:%SZ"), "rvdir": "older", "rvprop": "timestamp|content",
            "rvslots": "main", "format": "json", "formatversion": 2}, "Wikipedia")
        page = (body.get("query", {}).get("pages") or [{}])[0]
        if not page.get("revisions"):
            return "No such article (try another title)."
        rev = page["revisions"][0]
        if self.asof and rev["timestamp"] > self.now.strftime("%Y-%m-%dT%H:%M:%SZ"):
            raise ValueError("no revision from before the forecast time")
        text = re.sub(r"(?s)<ref[^>/]*/>|<ref.*?</ref>|<!--.*?-->", "", rev["slots"]["main"]["content"])
        text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", text)
        return f"{page['title']} (revision of {rev['timestamp']}):\n" + passages(text, find)

    async def t_open_page(self, url: str, find: str) -> str:
        if urlparse(url).scheme not in ("http", "https") or len(url) > 600:
            raise ValueError("invalid URL")
        host = (urlparse(url).hostname or "").rstrip(".").lower()
        if host == "metaculus.com" or host.endswith(".metaculus.com"):
            raise ValueError("Metaculus pages are not a data source")
        if not self.asof:
            # Refuse non-public addresses before any request. fetch_page's direct GET checks again,
            # pins the checked IP and re-checks every redirect hop (research_sources._safe_get).
            await _resolve_public(url)
            async with httpx.AsyncClient(timeout=TIMEOUT, headers=UA) as client:
                return passages(await fetch_page(client, url, 200_000), find)
        async with ARCHIVE_GATE:
            for wait in (5, 15, None):
                try:
                    return await self._archived_page(url, find)
                except httpx.TransportError:
                    if wait is None:
                        raise
                    await asyncio.sleep(wait)

    async def _archived_page(self, url: str, find: str) -> str:
        """Newest Internet Archive copy taken before asof; redirects to later copies are refused."""
        limit = self.now.strftime("%Y%m%d%H%M%S")
        rows = await self._json("https://web.archive.org/cdx/search/cdx", {
            "url": url, "to": limit, "filter": "statuscode:200", "limit": "-1", "output": "json",
            "fl": "timestamp,original"}, "Archive")
        if len(rows) < 2:
            return "This page has no archived copy from before the forecast time."
        stamp, original = rows[-1]
        target = f"https://web.archive.org/web/{stamp}id_/{original}"
        async with httpx.AsyncClient(timeout=TIMEOUT, headers=UA) as client:
            for _ in range(4):
                match = re.match(r"https?://web\.archive\.org/web/(\d{14})", target)
                if not match or match.group(1) > limit:
                    raise ValueError("no archived copy from before the forecast time")
                resp = await client.get(target)
                if resp.status_code not in (301, 302, 303, 307, 308):
                    break
                target = str(httpx.URL(target).join(resp.headers.get("location", "")))
        if resp.status_code >= 400:
            raise SourceError(f"Archive HTTP {resp.status_code}")
        kind = resp.headers.get("content-type", "").lower()
        if "pdf" in kind or "image" in kind or "octet" in kind:
            return "The archived copy is a binary file that cannot be read here."
        text = html_to_text(resp.text) if "html" in kind or "xml" in kind else resp.text
        return f"Archived copy of {match.group(1)[:8]}:\n" + passages(text, find)

    async def t_earthquakes(self, start: str, end: str, min_magnitude: float) -> str:
        first, last = datetime.fromisoformat(start[:10]), datetime.fromisoformat(end[:10]) + timedelta(days=1)
        last = min(last.replace(tzinfo=timezone.utc), self.now)
        body = await self._json("https://earthquake.usgs.gov/fdsnws/event/1/query", {
            "format": "geojson", "starttime": first.strftime("%Y-%m-%d"), "endtime": last.strftime("%Y-%m-%dT%H:%M:%S"),
            "minmagnitude": max(float(min_magnitude), 4.0), "orderby": "time", "limit": 1000}, "USGS")
        events = body.get("features", [])
        lines = [f"{datetime.fromtimestamp(e['properties']['time'] / 1000, tz=timezone.utc):%Y-%m-%d %H:%M} "
                 f"M{e['properties']['mag']} {e['properties']['place']}" for e in events[:60]]
        return f"{len(events)} event(s) (max 1000):\n" + "\n".join(lines)
