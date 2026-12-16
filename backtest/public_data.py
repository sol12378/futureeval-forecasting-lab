"""Resolved yes/no questions from public datasets, each with the market price at the time it was asked.

ForecastBench (CC BY-SA 4.0, github.com/forecastingresearch/forecastbench-datasets) and
Prophet Arena Subset 3000 (MIT, huggingface.co/datasets/prophetarena). Downloaded when needed, not redistributed here.
"""
from __future__ import annotations

import csv
import json
import os
from datetime import date, timedelta

import requests

FB_RAW = "https://raw.githubusercontent.com/forecastingresearch/forecastbench-datasets/main/datasets"
PA_CSV = "https://huggingface.co/datasets/prophetarena/Prophet-Arena-Subset-3000/resolve/main/subset_data_3000.csv"
MARKETS = ("polymarket", "kalshi", "manifold", "metaculus", "infer")


def _cached(url: str, folder: str) -> str:
    path = os.path.join(folder, url.rsplit("/", 1)[-1])
    if not os.path.exists(path):
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        with open(path, "wb") as f:
            f.write(response.content)
    return path


def _json(url: str, folder: str):
    with open(_cached(url, folder), encoding="utf-8") as f:
        return json.load(f)


def forecastbench(folder: str) -> list[dict]:
    # One round every two weeks; dates without a round answer 404 and are skipped.
    first, last = date(2025, 3, 2), date(2026, 12, 6)  # fixed end: the split must not change between runs
    rounds = ["2024-07-21"] + [str(first + timedelta(days=d)) for d in range(0, (last - first).days + 1, 14)]
    out: dict[tuple, dict] = {}
    for day in rounds:
        try:
            questions = _json(f"{FB_RAW}/question_sets/{day}-llm.json", folder)["questions"]
            resolutions = _json(f"{FB_RAW}/resolution_sets/{day}_resolution_set.json", folder)["resolutions"]
        except requests.HTTPError:
            continue  # the newest round has no resolutions yet
        settled = {}
        for r in resolutions:
            if r.get("resolved") and not isinstance(r["id"], list):
                settled.setdefault((r["source"], str(r["id"])), r)
        for q in questions:
            key = (q["source"], str(q["id"]))
            if q["source"] not in MARKETS or key not in settled or key in out:
                continue
            try:
                price = float(q["freeze_datetime_value"])
            except (TypeError, ValueError):
                continue
            result = settled[key]
            if result["resolved_to"] not in (0, 1):
                continue
            out[key] = {"id": f"fb:{q['source']}:{q['id']}", "source": q["source"], "asked": q["freeze_datetime"][:10],
                        "resolved": result["resolution_date"][:10], "price": price, "y": int(result["resolved_to"]),
                        "title": q["question"], "series": "", "research": "",
                        "text": f"{q['question']}\n{str(q.get('background') or '')[:1200]}".strip()}
    return list(out.values())


def _summaries(raw: str) -> str:
    """The web summaries stored with the question when it was asked."""
    try:
        return "\n".join(f"- {s.get('title', '')}: {s.get('summary', '')}" for s in json.loads(raw))[:8000]
    except (ValueError, TypeError, AttributeError):
        return ""


def prophet_arena(folder: str) -> list[dict]:
    """One market per event: the one priced closest to 50%, a choice that cannot depend on the outcome."""
    csv.field_size_limit(10**9)
    out = []
    with open(_cached(PA_CSV, folder), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            try:
                quotes, outcome = json.loads(r["market_data"]), json.loads(r["market_outcome"])
                mids = {k: (float(v["yes_bid"]) + float(v["yes_ask"])) / 200 for k, v in quotes.items()
                        if k in outcome and float(v["yes_ask"]) - float(v["yes_bid"]) <= 20}
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
            if not mids:
                continue
            name = min(sorted(mids), key=lambda k: abs(mids[k] - 0.5))
            # The stored rules belong to the event's first market, not to the outcome picked here. Say so, and skip
            # the few whose rules describe something else entirely.
            if outcome[name] not in (0, 1) or "qualifying event" in str(r["rules"]):
                continue
            out.append({"id": f"pa:{r['submission_id']}", "source": "prophet_arena:" + r["category"],
                        "asked": r["snapshot_time"][:10], "resolved": r["close_time"][:10], "price": mids[name],
                        "y": int(outcome[name]), "title": r["augmented_title"] or r["title"],
                        "series": r["event_ticker"].split("-")[0], "research": _summaries(r["sources"]),
                        "text": (f"{r['augmented_title'] or r['title']}\nOutcome in question: {name}\n"
                                 f"This resolves Yes if the outcome in question, \"{name}\", happens. The rules below were written "
                                 "for another outcome of the same event, so they may name a different answer or number: take "
                                 "the date, source and conditions from them, and apply these to the outcome in question.\n"
                                 f"Rules: {str(r['rules'])[:800]}")})
    return out
