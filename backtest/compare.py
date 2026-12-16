"""Offline comparison of ways to combine the saved agent forecasts (no LLM calls).

Pick on train, confirm on valid, and look at test once, with the single rule chosen before.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from backtest import scoring
from backtest.run import _native, as_question


def widen(question, forecast, kind: str, weight: float, factor: float = 2.5):
    """Mix in a much wider version of the same forecast: fat tails, nearly unchanged centre."""
    if kind == "binary":
        return (1 - weight) * forecast + weight * 0.5
    if kind == "multiple_choice":
        return [(1 - weight) * p + weight / len(forecast) for p in forecast]
    cdf = np.array(forecast)
    grid = np.linspace(0, 1, len(cdf))
    mid = float(np.interp(0.5, cdf, grid))
    wide = np.interp(mid + (grid - mid) / factor, grid, cdf)
    out = (1 - weight) * cdf + weight * wide
    if not question.open_lower_bound:
        out[0] = 0.0
    if not question.open_upper_bound:
        out[-1] = 1.0
    return np.maximum.accumulate(out).tolist()


def combos(row: dict, result: dict) -> dict:
    import agentic

    q = as_question(row)
    old = _native(row, row["forecast_values"])
    agents = result["agents"][:-1] if result["has_referee"] else result["agents"]
    good = [(a["spec"], a["forecast"]) for a in agents if a["forecast"] is not None]
    all_f = [f for _, f in good]
    mean = lambda fs: agentic.combine(q, fs, "mean")  # noqa: E731
    final = result["final"]
    out = {"referee": final, "agents median": agentic.combine(q, all_f), "agents mean": mean(all_f),
           "referee+agents mean": mean([final, mean(all_f)]), "old+referee": mean([old, final]),
           "old+agents mean": mean([old, mean(all_f)]), "old+referee+agents": mean([old, final, mean(all_f)]),
           "old wider 10%": widen(q, old, row["type"], 0.1)}
    without = [f for s, f in good if not s.startswith("gpt")]
    if without and len(without) < len(all_f):
        out["claude agents mean"] = mean(without)
    for w in (0.1, 0.2):
        out[f"referee wider {w:.0%}"] = widen(q, final, row["type"], w)
        out[f"old+referee wider {w:.0%}"] = widen(q, out["old+referee"], row["type"], w)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("results", nargs="+")
    parser.add_argument("--rule", default="", help="show one rule only (use this for test)")
    parser.add_argument("--questions", action="store_true")
    args = parser.parse_args()
    with open(args.dataset, encoding="utf-8") as f:
        rows = {r["question_id"]: r for r in json.load(f)}
    table: dict[str, list[tuple[str, float]]] = {}
    for path in args.results:
        with open(path, encoding="utf-8") as f:
            for result in json.load(f)["results"]:
                if "final" not in result:
                    continue
                row = rows[result["question_id"]]
                deltas = {k: scoring.delta(row, v, row["forecast_values"]) for k, v in combos(row, result).items()}
                for k, v in deltas.items():
                    table.setdefault(k, []).append((row["type"], v))
                if args.questions:
                    print(f"{row['post_id']} {row['type'][:8]:8s} ${result['cost']:.2f} old peer {result['old_spot_peer']:6.1f} "
                          + " ".join(f"{k}={deltas[k]:+.0f}" for k in ("referee", "agents mean", "old+referee"))
                          + " | " + " ".join(f"{a['spec'].split(':')[0]}{a['delta']:+.0f}" if a["delta"] is not None else "x"
                                             for a in result["agents"]) + f" | {row['title'][:70]}")
    for name, values in sorted(table.items(), key=lambda kv: -np.mean([v for _, v in kv[1]])):
        if args.rule and name != args.rule:
            continue
        s = scoring.summary([v for _, v in values])
        num = [v for t, v in values if t in scoring.CONTINUOUS]
        cat = [v for t, v in values if t not in scoring.CONTINUOUS]
        print(f"{name:26s} mean {s['mean']:+6.2f} se {s['se']} ci90 {s['ci90']} P(better) {s['p_better']:.2f} "
              f"wins {s['wins']}/{s['n']} worst {min(v for _, v in values):+.0f} | numeric {np.mean(num):+.1f} choice {np.mean(cat):+.1f}")


if __name__ == "__main__":
    main()
