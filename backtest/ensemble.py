"""Re-weigh the live ensemble's own stored predictions (exact, no LLM calls).

Each posted report contains every forecaster's full output, so any other way of combining the same
eight forecasts can be scored against the one that was submitted. Forecasters 1-4 are Claude, 5-8 GPT.
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np

from backtest import scoring
from backtest.compare import widen
from backtest.run import as_question

HEADING = re.compile(r"^## R1: Forecaster (\d+) Reasoning\s*$", re.M)


def members(row: dict) -> dict[int, object]:
    """Forecaster number -> probability | option list | CDF."""
    text = row["comment"]
    marks = list(HEADING.finditer(text))
    out = {}
    for i, m in enumerate(marks):
        body = text[m.end(): marks[i + 1].start() if i + 1 < len(marks) else len(text)]
        value = _parse(row, body)
        if value is not None:
            out[int(m.group(1))] = value
    return out


def _parse(row: dict, body: str):
    if row["type"] == "binary":
        found = re.findall(r"Probability:\W*([\d.]+)\s*%", body)
        return min(max(float(found[-1]) / 100, 0.01), 0.99) if found else None
    if row["type"] == "multiple_choice":
        found = dict(re.findall(r"^\W*Option_([A-Z])\W*:\W*([\d.]+)", body, re.M))
        probs = [float(found.get(chr(65 + i), "nan")) for i in range(len(row["options"]))]
        if any(np.isnan(probs)) or sum(probs) <= 0:
            return None
        probs = [max(p / sum(probs), 0.01) for p in probs]
        return [p / sum(probs) for p in probs]
    from forecasting_tools import NumericDistribution, Percentile

    found = re.findall(r"^\W*Percentile ([\d.]+)\W*:\W*(-?[\d,.]+)", body, re.M)
    if len(found) < 6:
        return None
    last = {float(p): float(v.replace(",", "").rstrip(".")) for p, v in found}
    try:
        dist = NumericDistribution.from_question(
            [Percentile(percentile=p / 100, value=v) for p, v in sorted(last.items())], as_question(row))
        return [pt.percentile for pt in dist.get_cdf()]
    except Exception:  # noqa: BLE001 - an unusual answer format: leave this member out
        return None


def weighted(values: list, weights: list[float], how: str):
    arr, w = np.array(values, dtype=float), np.array(weights, dtype=float)
    if how == "mean":
        return np.average(arr, axis=0, weights=w).tolist()
    repeated = np.repeat(arr, [int(x) for x in w], axis=0)
    return np.median(repeated, axis=0).tolist()


def rules(row: dict, got: dict[int, object]) -> dict:
    claude = [v for k, v in got.items() if k <= 4]
    gpt = [v for k, v in got.items() if k > 4]
    out = {}
    for how in ("median", "mean"):
        for name, (a, b) in {"4:4": (1, 1), "claude x2": (2, 1), "claude x3": (3, 1), "claude only": (1, 0),
                             "gpt only": (0, 1)}.items():
            values = (claude if a else []) + (gpt if b else [])
            weights = ([a] * len(claude) if a else []) + ([b] * len(gpt) if b else [])
            if not values:
                continue
            f = weighted(values, weights, how)
            if row["type"] == "multiple_choice":
                f = [max(p, 0.01) for p in f]
                f = [p / sum(f) for p in f]
            out[f"{name} {how}"] = f
            for w in (0.05, 0.1):
                out[f"{name} {how} +wide {w:.0%}"] = widen(as_question(row), f, row["type"], w)
    # Chosen on train + valid before test was opened: Claude counts double, except for numbers.
    out["CANDIDATE"] = out["4:4 median" if row["type"] in scoring.CONTINUOUS else "claude x2 median"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--rule", default="")
    args = parser.parse_args()
    with open(args.dataset, encoding="utf-8") as f:
        rows = [r for r in json.load(f) if r["split"] in args.split.split(",")]
    table: dict[str, list[tuple[str, float]]] = {}
    used = 0
    for row in rows:
        got = members(row)
        if len(HEADING.findall(row["comment"])) != 8 or len(got) < 7:
            continue
        used += 1
        try:
            base = rules(row, got)
        except KeyError:
            continue  # one provider missing entirely
        old = row["forecast_values"]
        table.setdefault("(rebuilt 4:4 median vs submitted)", []).append((row["type"], scoring.delta(row, base["4:4 median"], old)))
        for name, f in base.items():
            table.setdefault(name, []).append((row["type"], scoring.delta(row, f, base["4:4 median"])))
    print(f"{args.split}: {used} of {len(rows)} questions usable")
    for name, values in sorted(table.items(), key=lambda kv: -np.mean([v for _, v in kv[1]])):
        if args.rule and name != args.rule:
            continue
        s = scoring.summary([v for _, v in values])
        num = [v for t, v in values if t in scoring.CONTINUOUS]
        cat = [v for t, v in values if t not in scoring.CONTINUOUS]
        print(f"{name:34s} mean {s['mean']:+6.2f} se {s['se']} ci90 {s['ci90']} P(better) {s['p_better']:.2f} "
              f"wins {s['wins']}/{s['n']} worst {min(v for _, v in values):+.0f} | numeric {np.mean(num):+.1f} choice {np.mean(cat):+.1f}")


if __name__ == "__main__":
    main()
