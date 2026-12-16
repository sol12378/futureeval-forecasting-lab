"""Numeric questions made from public time series, all asked after the models' training cutoff.

"What will <series> be on <date>?", a few observations ahead, with the history known when asked. The answer is the
value published later, so nothing can leak. Splits are fixed before any method is scored:
- cv      asked July to September 2026
- N1, N2  asked October to December 2026, sealed, divided by series; each opened once for one chosen method
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import random
import statistics
import time
from datetime import date, datetime, timedelta, timezone

import requests

START, END = "2025-10-01", "2026-12-12"
SEED = "series-2026-12-16"
FRED = {
    "DGS2": ("US 2-year Treasury yield", "%", "rates"), "DGS10": ("US 10-year Treasury yield", "%", "rates"),
    "DGS30": ("US 30-year Treasury yield", "%", "rates"), "T10YIE": ("US 10-year breakeven inflation rate", "%", "rates"),
    "BAMLH0A0HYM2": ("ICE BofA US high yield option-adjusted spread", "%", "rates"), "MORTGAGE30US": ("US 30-year fixed mortgage rate (Freddie Mac)", "%", "weekly"),
    "DCOILWTICO": ("WTI crude oil spot price", "USD per barrel", "commodities"), "DCOILBRENTEU": ("Brent crude oil spot price", "USD per barrel", "commodities"),
    "DHHNGSP": ("Henry Hub natural gas spot price", "USD per million BTU", "commodities"), "GASREGW": ("US regular gasoline average price", "USD per gallon", "weekly"),
    "VIXCLS": ("CBOE Volatility Index (VIX) close", "points", "equities"), "SP500": ("S&P 500 close", "points", "equities"),
    "DJIA": ("Dow Jones Industrial Average close", "points", "equities"), "NASDAQCOM": ("Nasdaq Composite close", "points", "equities"),
    "NIKKEI225": ("Nikkei 225 close", "points", "equities"), "DTWEXBGS": ("nominal broad US dollar index", "index", "fx"),
    "ICSA": ("US initial jobless claims (seasonally adjusted)", "claims", "weekly"), "CCSA": ("US continued jobless claims (seasonally adjusted)", "claims", "weekly"),
    "WALCL": ("Federal Reserve total assets", "million USD", "weekly"), "RRPONTSYD": ("Fed overnight reverse repo volume", "billion USD", "rates"),
}
ECB = "USD JPY GBP CHF SEK NOK PLN HUF CZK TRY CNY INR KRW BRL MXN ZAR AUD CAD THB IDR".split()
COINS = "BTC ETH SOL XRP DOGE LTC AVAX LINK".split()
WIKI = ["Bitcoin", "ChatGPT", "Donald_Trump", "World_War_II", "YouTube", "Cristiano_Ronaldo", "Elon_Musk", "Taylor_Swift", "United_States", "Earthquake"]
CITIES = {"New York": (40.71, -74.01), "London": (51.51, -0.13), "Tokyo": (35.68, 139.69), "Delhi": (28.61, 77.21), "Sydney": (-33.87, 151.21), "Chicago": (41.88, -87.63)}
STATES = {"California": "06", "Texas": "48", "Florida": "12", "Colorado": "08", "Georgia": "13", "New York": "36"}


def _get(url: str, folder: str, secret: dict | None = None) -> str:
    """Text of a page, cached. `secret` parameters are sent but never appear in a file name or an error."""
    path = os.path.join(folder, "ts_" + hashlib.sha256(url.encode()).hexdigest()[:20])
    if not os.path.exists(path):
        for attempt in range(3):
            try:
                response = requests.get(url, params=secret, timeout=40, headers={"User-Agent": "forecasting-backtest (open-source)"})
                if response.status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(3 * (attempt + 1))
        else:
            raise RuntimeError(f"no data from {url.split('?')[0]}")
        with open(path, "w", encoding="utf-8") as f:
            f.write(response.text)
    with open(path, encoding="utf-8") as f:
        return f.read()


def _days(start: str, end: str):
    d, last = date.fromisoformat(start), date.fromisoformat(end)
    while d <= last:
        yield d
        d += timedelta(days=1)


def load_series(folder: str) -> tuple[list[dict], list[str]]:
    """Every series as {id, name, unit, family, step (smallest reported unit), points [(date, value)]}."""
    out, failed = [], []

    def add(sid, name, unit, family, step, points, count=False):
        points = sorted((d, v) for d, v in points if START <= d <= END)
        out.append({"id": sid, "name": name, "unit": unit, "family": family, "step": step, "count": count, "points": points})

    def attempt(label, build):
        try:
            build()
        except Exception as exc:  # noqa: BLE001 - one missing source must not stop the rest
            failed.append(f"{label}: {type(exc).__name__}")

    def fred(sid, name, unit, family):
        key = (os.environ.get("FRED_API_KEY") or "").strip()
        if key:  # the plain CSV download hangs from GitHub's servers
            found = json.loads(_get(f"https://api.stlouisfed.org/fred/series/observations?series_id={sid}&observation_start={START}&file_type=json",
                                    folder, {"api_key": key}))["observations"]
            rows = [(o["date"], o["value"]) for o in found]
        else:
            rows = list(csv.reader(io.StringIO(_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={START}", folder))))[1:]
        values = [(d, v) for d, v in rows if v not in ("", ".")]
        decimals = max(len(v.split(".")[1]) if "." in v else 0 for _, v in values)
        add(f"fred:{sid}", name, unit, family, 10.0 ** -decimals, [(d, float(v)) for d, v in values])

    for sid, (name, unit, family) in FRED.items():
        attempt(sid, lambda: fred(sid, name, unit, family))

    def ecb(code):
        rows = csv.DictReader(io.StringIO(_get(f"https://data-api.ecb.europa.eu/service/data/EXR/D.{code}.EUR.SP00.A?startPeriod={START}&format=csvdata", folder)))
        values = [(r["TIME_PERIOD"], r["OBS_VALUE"]) for r in rows if r["OBS_VALUE"]]
        decimals = max(len(v.split(".")[1]) if "." in v else 0 for _, v in values)
        add(f"ecb:{code}", f"ECB euro reference rate, {code} per 1 EUR", code, "fx", 10.0 ** -decimals, [(d, float(v)) for d, v in values])

    for code in ECB:
        attempt(code, lambda: ecb(code))

    def coin(code):
        points = {}
        for a, b in (("2025-10-01", "2026-04-01"), ("2026-04-02", "2026-10-01"), ("2026-10-02", END)):
            for row in json.loads(_get(f"https://api.exchange.coinbase.com/products/{code}-USD/candles?granularity=86400&start={a}&end={b}", folder)):
                points[datetime.fromtimestamp(row[0], tz=timezone.utc).date().isoformat()] = float(row[4])
        price = statistics.median(points.values())
        add(f"coin:{code}", f"{code} price in USD at the UTC daily close (Coinbase)", "USD", "crypto", 10.0 ** (math.floor(math.log10(price)) - 4), points.items())

    for code in COINS:
        attempt(code, lambda: coin(code))

    def wiki(title):
        items = json.loads(_get("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
                                f"{title}/daily/{START.replace('-', '')}/{END.replace('-', '')}", folder))["items"]
        add(f"wiki:{title}", f"daily user pageviews of the English Wikipedia article \"{title.replace('_', ' ')}\"", "views", "attention", 1.0,
            [(f"{i['timestamp'][:4]}-{i['timestamp'][4:6]}-{i['timestamp'][6:8]}", float(i["views"])) for i in items])

    for title in WIKI:
        attempt(title, lambda: wiki(title))

    def weather(city):
        lat, lon = CITIES[city]
        daily = json.loads(_get(f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={START}&end_date={END}"
                                "&daily=temperature_2m_max&timezone=UTC", folder))["daily"]
        add(f"temp:{city}", f"daily maximum temperature in {city} (Open-Meteo archive)", "degrees C", "weather", 0.1,
            [(d, v) for d, v in zip(daily["time"], daily["temperature_2m_max"]) if v is not None])

    for city in CITIES:
        attempt(city, lambda: weather(city))

    def drought(state):
        rows = csv.DictReader(io.StringIO(_get("https://usdmdataservices.unl.edu/api/StateStatistics/GetDroughtSeverityStatisticsByAreaPercent"
                                               f"?aoi={STATES[state]}&startdate=10/1/2025&enddate=12/12/2026&statisticsType=1", folder)))
        add(f"drought:{state}", f"share of {state} that is abnormally dry or in drought (D0-D4, US Drought Monitor, weekly)", "%", "weekly", 0.01,
            [(f"{r['MapDate'][:4]}-{r['MapDate'][4:6]}-{r['MapDate'][6:8]}", float(r["D0"])) for r in rows])

    for state in STATES:
        attempt(state, lambda: drought(state))

    def sunspots():
        rows = [[c.strip() for c in line.split(";")] for line in _get("https://www.sidc.be/SILSO/INFO/sndtotcsv.php", folder).splitlines()[-600:]]
        add("sun:daily", "daily international sunspot number (SILSO)", "sunspot number", "counts", 1.0,
            [(f"{r[0]}-{int(r[1]):02d}-{int(r[2]):02d}", float(r[4])) for r in rows if len(r) > 4 and float(r[4]) >= 0], True)

    attempt("sunspots", sunspots)

    def quakes(magnitude):
        days: dict[str, int] = {d.isoformat(): 0 for d in _days(START, END)}
        for a, b in (("2025-10-01", "2026-02-01"), ("2026-02-01", "2026-06-01"), ("2026-06-01", "2026-10-01"), ("2026-10-01", "2026-12-13")):
            text = _get(f"https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime={a}&endtime={b}&minmagnitude={magnitude}", folder)
            for r in csv.DictReader(io.StringIO(text)):
                if r["time"][:10] in days:
                    days[r["time"][:10]] += 1
        add(f"quakes:{magnitude}", f"number of earthquakes of magnitude {magnitude} or more worldwide in one UTC day (USGS)", "earthquakes", "counts", 1.0,
            [(d, float(n)) for d, n in days.items()], True)

    for magnitude in ("4.5", "5.0"):
        attempt(f"quakes {magnitude}", lambda: quakes(magnitude))

    def launches():
        days = {d.isoformat(): 0 for d in _days(START, END)}
        url = "https://ll.thespacedevs.com/2.3.0/launches/previous/?limit=100&mode=list&net__gte=2025-10-01"
        while url:
            page = json.loads(_get(url, folder))
            for r in page["results"]:
                if r["net"][:10] in days:
                    days[r["net"][:10]] += 1
            url = page["next"]
        values = list(days.items())
        add("launch:week", "number of orbital launch attempts worldwide in the 7 days ending on the given UTC day (Launch Library)", "launches", "counts", 1.0,
            [(values[i][0], float(sum(n for _, n in values[i - 6:i + 1]))) for i in range(6, len(values))], True)

    attempt("launches", launches)

    def losses():
        rows = json.loads(_get("https://raw.githubusercontent.com/PetroIvaniuk/2022-Ukraine-Russia-War-Dataset/main/data/russia_losses_personnel.json", folder))
        add("ua:losses", "Russian personnel losses for one day as reported by Ukraine's General Staff", "people", "counts", 10.0,
            [(b["date"], float(b["personnel"] - a["personnel"])) for a, b in zip(rows, rows[1:])])

    attempt("losses", losses)

    def geomagnetic():
        data = json.loads(_get(f"https://kp.gfz.de/app/json/?start={START}T00:00:00Z&end={END}T23:59:59Z&index=Ap", folder))
        add("gfz:Ap", "daily geomagnetic Ap index (GFZ Potsdam)", "index", "counts", 1.0, [(d[:10], float(v)) for d, v in zip(data["datetime"], data["Ap"])], True)

    attempt("Ap", geomagnetic)
    return out, failed


def questions(series: list[dict], per_period: int = 4) -> list[dict]:
    rows = []
    for s in series:
        points = s["points"]
        weekly = len(points) < 90
        for split, start, end in (("cv", "2026-07-03", "2026-09-30"), ("sealed", "2026-10-02", END)):
            rng = random.Random(f"{SEED}:{s['id']}:{split}")
            span = [i for i, (d, _) in enumerate(points) if start <= d <= end]
            for k in range(per_period):
                part = span[len(span) * k // per_period: len(span) * (k + 1) // per_period]
                ahead = rng.randint(1, 2) if weekly else rng.randint(2, 8)
                options = [i for i in part if points[min(i + ahead, len(points) - 1)][0] <= end and i + ahead < len(points) and i >= 30]
                if not options:
                    continue
                i = rng.choice(options)
                past = points[: i + 1]
                moves = [abs(past[j][1] - past[j - ahead][1]) for j in range(ahead, len(past))]
                scale = max(statistics.fmean(sorted(moves)[: max(1, int(len(moves) * 0.95))]), 2 * s["step"])
                half, centre = scale * rng.uniform(4, 8), past[-1][1] + scale * rng.uniform(-1.5, 1.5)
                low, high = centre - half, centre + half
                floor_zero = min(v for _, v in past) >= 0
                if floor_zero and low < 0:
                    low = 0.0
                step = s["step"]
                discrete = (high - low) / step <= 190  # as on Metaculus: one bin per value that can be reported
                if discrete:
                    low, high = math.floor(low / step) * step - step / 2, math.ceil(high / step) * step + step / 2
                size = round((high - low) / step) + 1 if discrete else 201
                block = "cv" if split == "cv" else ("N1" if int(hashlib.sha256(f"{SEED}:{s['id']}".encode()).hexdigest(), 16) % 2 else "N2")
                rows.append({
                    "id": f"{s['id']}@{past[-1][0]}+{ahead}", "series": s["id"], "name": s["name"], "unit": s["unit"], "family": s["family"],
                    "type": "discrete" if discrete else "numeric", "asked": past[-1][0], "resolves": points[i + ahead][0], "ahead": ahead,
                    "history": [[d, v] for d, v in past], "resolution": points[i + ahead][1], "step": step, "split": block,
                    "scaling": {"range_min": low, "range_max": high, "zero_point": None}, "cdf_size": size,
                    "open_lower_bound": not (floor_zero and low <= 0), "open_upper_bound": True,
                })
    return rows


def build(folder: str) -> tuple[list[dict], list[str]]:
    series, failed = load_series(folder)
    return questions(series), failed


def fingerprint(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps([[r["id"], r["resolution"]] for r in rows]).encode()).hexdigest()[:12]
