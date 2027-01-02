"""The evidence for every later improvement: what each method would have forecast, stored with the question.

The block is written into the bot's own private comment on Metaculus, never into this public repository, because the
question is still open at that moment. backtest/live_report.py reads it back after the question has resolved.
"""
from __future__ import annotations

import json
import re

TITLE = "## Method record (machine readable)"
BLOCK = re.compile(re.escape(TITLE) + r"\s*```json\s*(\{.*?\})\s*```", re.S)
VERSION = 1


def _round(value):
    return [round(float(v), 7) for v in value] if isinstance(value, (list, tuple)) else round(float(value), 5)


def dump(submitted_as: str, variants: dict, agents: list, **extra) -> str:
    body = {"v": VERSION, "submitted_as": submitted_as,
            "variants": {name: _round(v) for name, v in variants.items() if v is not None},
            "agents": [{"name": a.spec, "cost": round(a.cost, 4), "rounds": a.rounds, "tools": len(a.tools), "error": a.error}
                       for a in agents], **extra}
    return f"{TITLE}\n```json\n{json.dumps(body, separators=(',', ':'))}\n```"


def parse(text: str) -> dict | None:
    found = BLOCK.findall(text or "")
    if not found:
        return None
    try:
        data = json.loads(found[-1])
    except ValueError:
        return None
    return data if isinstance(data, dict) and isinstance(data.get("variants"), dict) else None
