"""Exact change in peer score between two forecasts of the same resolved question.

Metaculus peer score = 100 x (ln p_ours - mean of the others' ln p), halved for continuous
questions. The others' part is identical for both forecasts, so it cancels:
    delta = 100 x ln(p_new / p_old)          binary, multiple choice
    delta =  50 x ln(p_new / p_old)          numeric, discrete, date
where p is the probability given to what happened (for continuous: to its CDF bucket).
"""
from __future__ import annotations

import math
import random
import statistics
from datetime import datetime, timezone

CONTINUOUS = ("numeric", "discrete", "date")


def location(value: float, scaling: dict) -> float:
    low, high, zero = scaling["range_min"], scaling["range_max"], scaling.get("zero_point")
    if zero is None:
        return (value - low) / (high - low)
    ratio = (high - zero) / (low - zero)
    return (math.log((value - low) * (ratio - 1) + (high - low)) - math.log(high - low)) / math.log(ratio)


def outcome_probability(row: dict, forecast) -> float:
    """Probability the forecast gave to the resolution."""
    resolution = row["resolution"]
    if row["type"] == "binary":
        p = forecast[-1] if isinstance(forecast, list) else forecast
        return p if resolution == "yes" else 1 - p
    if row["type"] == "multiple_choice":
        return forecast[row["options"].index(resolution)]
    cdf = forecast
    if resolution == "below_lower_bound":
        return cdf[0]
    if resolution == "above_upper_bound":
        return 1 - cdf[-1]
    if row["type"] == "date":
        value = datetime.fromisoformat(resolution.replace("Z", "+00:00"))
        value = (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).timestamp()
    else:
        value = float(resolution)
    loc = location(value, row["scaling"])
    if loc < 0:
        return cdf[0]
    if loc > 1:
        return 1 - cdf[-1]
    n = len(cdf) - 1
    bucket = max(math.ceil(loc * n - 1e-9), 1)  # bucket i covers (x[i-1], x[i]]; the minimum belongs to bucket 1
    return cdf[bucket] - cdf[bucket - 1]


def baseline_score(row: dict, forecast) -> float:
    """Our own recomputation of Metaculus' baseline score, to check the scoring code against theirs."""
    p = outcome_probability(row, forecast)
    if row["type"] == "binary":
        return 100 * math.log2(p / 0.5)
    if row["type"] == "multiple_choice":
        k = len(row["options"])
        return 100 * math.log(p * k) / math.log(k)
    n = len(forecast) - 1
    open_bounds = int(bool(row["open_lower_bound"])) + int(bool(row["open_upper_bound"]))
    outside = row["resolution"] in ("below_lower_bound", "above_upper_bound")
    base = 0.05 if outside else (1 - 0.05 * open_bounds) / n
    return 50 * math.log(p / base)


def delta(row: dict, new, old) -> float:
    ratio = max(outcome_probability(row, new), 1e-6) / max(outcome_probability(row, old), 1e-6)
    return (50 if row["type"] in CONTINUOUS else 100) * math.log(ratio)


def summary(deltas: list[float], seed: int = 7, rounds: int = 10000) -> dict:
    """Mean, standard error and bootstrap interval of paired differences."""
    if not deltas:
        return {"n": 0}
    rng = random.Random(seed)
    n = len(deltas)
    means = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(rounds))
    return {
        "n": n, "mean": round(statistics.fmean(deltas), 2), "median": round(statistics.median(deltas), 2),
        "se": round(statistics.stdev(deltas) / math.sqrt(n), 2) if n > 1 else None,
        "ci90": [round(means[int(0.05 * rounds)], 2), round(means[int(0.95 * rounds)], 2)],
        "p_better": round(sum(m > 0 for m in means) / rounds, 3),
        "wins": sum(d > 0 for d in deltas),
    }
