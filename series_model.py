"""Distributions for numeric questions: build a CDF from percentiles, and a statistical forecast from a series' history.

Pure functions on plain lists, shared by the live bot and the backtests.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

NORMAL = NormalDist()
FLOOR = 0.01  # share spread evenly, as Metaculus requires a little probability everywhere


def grid(scaling: dict, size: int) -> np.ndarray:
    low, high, zero = scaling["range_min"], scaling["range_max"], scaling.get("zero_point")
    t = np.linspace(0, 1, size)
    if zero is None:
        return low + t * (high - low)
    ratio = (high - zero) / (low - zero)
    return low + (high - low) * (ratio ** t - 1) / (ratio - 1)


def finish(cdf: np.ndarray, open_low: bool, open_high: bool) -> np.ndarray:
    """Closed bounds hold all the mass, every step gets a minimum, nothing decreases."""
    cdf = np.clip(np.asarray(cdf, dtype=float), 0, 1)
    low, high = (cdf[0] if open_low else 0.0), (cdf[-1] if open_high else 1.0)
    if high - low < 1e-6:  # everything lies outside the range
        low, high = min(low, 0.98), max(high, min(low, 0.98) + 0.01)
    inside = np.maximum.accumulate(np.clip(cdf, low, high))
    inside[0], inside[-1] = low, high
    t = np.linspace(0, 1, len(cdf))
    even = (0.001 if open_low else 0.0) + t * (1 - (0.001 if open_low else 0.0) - (0.001 if open_high else 0.0))
    return (1 - FLOOR) * inside + FLOOR * even


def smooth_cdf(percentiles: dict[float, float], x: np.ndarray, width: float = 1.0) -> np.ndarray:
    """Join percentiles by straight lines on the normal scale, so the tails fall off like a bell curve instead of flat.

    `width` stretches (above 1) or narrows the distribution around its median.
    """
    points = sorted(percentiles.items())
    z = np.array([NORMAL.inv_cdf(p) for p, _ in points])
    v = np.maximum.accumulate(np.array([float(a) for _, a in points]))
    span = max(v[-1] - v[0], 1e-9)
    v = v + np.arange(len(v)) * span * 1e-6  # ties
    middle = float(np.interp(0.0, z, v))
    v = middle + (v - middle) * width
    inner = np.interp(x, v, z)
    # Tail slope from the outer part of the body, not from the last two points alone.
    k = max(len(v) // 3, 1)
    low_slope, high_slope = (z[k] - z[0]) / (v[k] - v[0]), (z[-1] - z[-1 - k]) / (v[-1] - v[-1 - k])
    inner = np.where(x < v[0], z[0] + (x - v[0]) * low_slope, inner)
    inner = np.where(x > v[-1], z[-1] + (x - v[-1]) * high_slope, inner)
    return np.array([NORMAL.cdf(float(a)) for a in np.clip(inner, -8, 8)])


def history_candidates(values: list[float], ahead: int) -> dict[str, np.ndarray]:
    """Equally likely outcomes `ahead` steps on: the last value plus past moves, and past levels themselves."""
    v = np.asarray(values, dtype=float)
    recent = v[-(120 + ahead):]
    moves = recent[ahead:] - recent[:-ahead]
    out = {"moves": v[-1] + moves, "levels": v[-60:]}
    if (recent > 0).all() and recent.max() / recent.min() > 1.05:
        out["moves"] = v[-1] * recent[ahead:] / recent[:-ahead]
    week = v[-7 * 16:][::-1][(-ahead) % 7::7]  # same weekday, when observations are daily
    if len(week) >= 8:
        out["weekday"] = week
    return out


def kernel_cdf(samples: np.ndarray, x: np.ndarray, step: float) -> np.ndarray:
    n = len(samples)
    spread = min(samples.std(), (np.quantile(samples, 0.75) - np.quantile(samples, 0.25)) / 1.34 or samples.std())
    width = max(0.9 * spread * n ** -0.2, step * 0.6, 1e-9)
    z = (x[:, None] - samples[None, :]) / width
    return 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2))).mean(1)


def history_cdf(values: list[float], ahead: int, x: np.ndarray, step: float, checks: int = 24) -> np.ndarray:
    """Blend of the candidates, weighted by how well each predicted this series' own recent past."""
    v = list(values)
    score: dict[str, float] = {}
    for c in range(checks):
        end = len(v) - ahead - c * max(1, ahead // 2)
        if end < 30:
            break
        actual = v[end - 1 + ahead]
        for name, samples in history_candidates(v[:end], ahead).items():
            edge = np.array([actual - step / 2 - 0.02 * abs(samples.std()), actual + step / 2 + 0.02 * abs(samples.std())])
            mass = np.diff(kernel_cdf(samples, edge, step))[0]
            score[name] = score.get(name, 0.0) + math.log(max(mass, 1e-5))
    now = history_candidates(v, ahead)
    names = [n for n in now if n in score] or ["moves"]
    best = max((score.get(n, 0.0) for n in names))
    weights = np.array([math.exp(max((score.get(n, 0.0) - best) / 2, -50)) for n in names])
    weights /= weights.sum()
    return sum(w * kernel_cdf(now[n], x, step) for w, n in zip(weights, names))
