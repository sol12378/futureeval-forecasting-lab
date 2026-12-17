"""Calculated distribution for number questions: one GPT call turns the data desk's figures into percentiles.

The call sees the question and the desk's report, never the forecasts. Its distribution is mixed with the
ensemble's, so a calculation moves the forecast itself instead of being one more text among many.
Questions it cannot calculate keep the ensemble's forecast unchanged.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import numpy as np

import data_desk
from series_model import finish, smooth_cdf

logger = logging.getLogger(__name__)

WEIGHT = 0.5  # share of the calculated distribution
LEVELS = (1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99)
FEW_OUTCOMES = 25  # up to this many possible values: ask for the probability of each one

RULES = """You turn a calculation into a probability distribution. A data analyst has fetched the official figures for the question
below. Work only from that report and the question; you have no other information.

1. computable: true only if the report lets you either calculate the outcome from known inputs or from a rule the source
   follows, or measure from past observations of the same quantity how far it moves over the time that is left. false if the
   answer would rest mainly on judging news or people's decisions, or if the report has no current official value.
2. Centre: the result of the calculation. Adjust it only for facts the report gives in numbers (what is already fixed,
   season, weekday, an official forecast or futures price for the same date).
3. Width: the measured past error of that calculation, or past moves over the same remaining time. Do not add width for
   general caution, and do not go narrower than what was measured. With few past cases, allow for the small sample.
4. Respect the unit, the rounding, the exact day and hour, and any limit the outcome cannot pass."""


@dataclass
class Calculation:
    computable: bool = False
    basis: str = ""
    percentiles: dict[float, float] = field(default_factory=dict)  # share below -> value
    probabilities: dict[float, float] = field(default_factory=dict)  # value -> probability
    cost: float = 0.0
    error: str | None = None


def outcome_values(x, discrete: bool) -> list[float]:
    """The possible values of a discrete question with few outcomes, else nothing. `x` are the bucket edges."""
    if not discrete or len(x) - 1 > FEW_OUTCOMES:
        return []
    return [round((float(a) + float(b)) / 2, 6) for a, b in zip(x, x[1:])]


def prompt(question_block: str, report: str, asked: str, values: list[float]) -> str:
    if values:
        shape = ('"probabilities": {"<value>": <probability>, ...} for the possible values ' + ", ".join(f"{v:g}" for v in values)
                 + " (add a value beyond either end if the outcome can lie there); they sum to 1")
    else:
        shape = ('"percentiles": {' + ", ".join(f'"{p}": <value>' for p in LEVELS) + "}, values never falling, plain numbers")
    return (f"It is {asked} UTC.\n\n{RULES}\n\n{question_block}\n\n## Report of the data analyst\n{report}\n\n"
            f'Answer with one JSON object only: {{"computable": true or false, "basis": "<the calculation and the measured error, under 60 words>", '
            f"{shape}}}. Leave the distribution empty if computable is false.")


def parse(text: str) -> Calculation:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON")
    data = json.loads(text[start:end + 1])
    calc = Calculation(computable=data.get("computable") is True, basis=str(data.get("basis") or "")[:600])
    if not calc.computable:
        return calc
    number = lambda v: float(str(v).replace(",", ""))  # noqa: E731
    if data.get("probabilities"):
        found = {number(k): number(v) for k, v in data["probabilities"].items()}
        total = sum(found.values())
        if any(not np.isfinite(k) or not 0 <= v <= 1 for k, v in found.items()) or not 0.97 <= total <= 1.03:
            raise ValueError("bad probabilities")
        calc.probabilities = {k: v / total for k, v in sorted(found.items())}
    else:
        found = {number(k) / 100: number(v) for k, v in (data.get("percentiles") or {}).items()}
        values = [found[k] for k in sorted(found)]
        if (len(found) < 7 or not all(0 < k < 1 for k in found) or not np.isfinite(values).all()
                or any(a > b for a, b in zip(values, values[1:])) or values[0] == values[-1]):
            raise ValueError("bad percentiles")
        calc.percentiles = dict(sorted(found.items()))
    return calc


async def calculate(question_block: str, report: str, asked: str, values: list[float], effort: str = "high", pool=None, call=None) -> Calculation:
    """Never raises: a failed call or an unusable answer simply gives no calculation."""
    import litellm

    cost = 0.0
    try:
        response = await (call or data_desk._call)(
            pool, model=data_desk.MODEL, input=[{"role": "user", "content": prompt(question_block, report, asked, values)}],
            reasoning={"effort": effort}, store=False)
        try:
            cost = float(litellm.completion_cost(completion_response=response))
        except Exception:  # noqa: BLE001 - the budget guard books unpriced calls itself
            pass
        result = parse(data_desk._text([data_desk._plain(item) for item in response.output]))
    except Exception as exc:  # noqa: BLE001
        result = Calculation(error=type(exc).__name__)
        logger.warning("calculation failed: %s", type(exc).__name__)
    result.cost = cost
    return result


def to_cdf(calc: Calculation, x, open_low: bool, open_high: bool) -> list[float] | None:
    """The calculation on the question's own axis `x`, or None when there is none."""
    x = np.asarray(x, dtype=float)
    if not calc.computable or not (calc.percentiles or calc.probabilities):
        return None
    if calc.probabilities:
        margin = (x[-1] - x[0]) / (len(x) - 1) * 1e-6
        raw = np.array([sum(p for v, p in calc.probabilities.items() if v <= edge + margin) for edge in x])
    else:
        raw = smooth_cdf(calc.percentiles, x)
    return finish(raw, open_low, open_high).tolist()


def mix(base, calculated, weight: float = WEIGHT) -> list[float]:
    return ((1 - weight) * np.asarray(base, dtype=float) + weight * np.asarray(calculated, dtype=float)).tolist()
