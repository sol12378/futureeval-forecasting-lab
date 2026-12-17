"""Loop 4: calculated distributions from the desk reports already saved by the shadow run. Nothing is ever posted.

Reads the saved forecasts (--saved) and the question texts (--questions, exported again), asks for one
calculation per number question, and stores it next to the forecasts. `backtest.shadow score` compares.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os

import calc_forecast
from series_model import grid


def number_rows(saved: list[dict], texts: list[dict]) -> list[dict]:
    """Finished number questions of the shadow run that are still unresolved, each with its question text."""
    posts = {r["post_id"]: r["post"] for r in texts if not r.get("resolution")}
    return [{**r, "post": posts[r["post_id"]]} for r in saved
            if r.get("with_desk") and r["type"] in ("numeric", "discrete") and r["post_id"] in posts]


async def run(rows: list[dict], guard, pool, args) -> list[dict]:
    import agentic
    from backtest.run import as_question

    gate, finished = asyncio.Semaphore(args.parallel), []

    async def one(row: dict) -> None:
        out = {k: v for k, v in row.items() if k != "post"}
        async with gate:
            try:
                guard.assert_can_spend("calculation")
                x = grid(row["scaling"], len(row["base"][0]))
                calc = await calc_forecast.calculate(agentic._question_block(as_question(row)), row["desk"]["text"], row["at"][:16].replace("T", " "),
                                                     calc_forecast.outcome_values(x, row["type"] == "discrete"), args.effort, pool)
                out["calc"] = {**calc.__dict__, "cdf": calc_forecast.to_cdf(calc, x, row["open_lower_bound"], row["open_upper_bound"])}
            except Exception as exc:  # noqa: BLE001 - counts as "no calculation"
                out["calc"] = {"error": type(exc).__name__, "cdf": None}
        finished.append(out)
        # Public log: no forecasts here.
        print(f"{len(finished)}/{len(rows)} post {row['post_id']} {out['calc'].get('error') or ('calculated' if out['calc']['cdf'] else 'not computable')}, "
              f"run ${guard.run_total():.2f}", flush=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(finished, f, ensure_ascii=False)

    await asyncio.gather(*(one(r) for r in rows))
    return finished


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--saved", default="shadow/results.json")
    parser.add_argument("--questions", default="shadow_questions.json")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-first", type=int, default=0)
    parser.add_argument("--only", default="", help="comma list of post ids")
    parser.add_argument("--out", default="results.json")
    args = parser.parse_args()

    from api_keys import KeyPool
    from budget_guard import BudgetGuard

    assert os.environ.get("METACULUS_TOKEN") == "none", "this step must not hold a real Metaculus token"
    with open(args.saved, encoding="utf-8") as f:
        saved = json.load(f)
    with open(args.questions, encoding="utf-8") as f:
        texts = json.load(f)
    rows = sorted(number_rows(saved, texts), key=lambda r: r["question_id"])
    print(f"{len(rows)} number questions with a saved report")
    rows = [r for r in rows if not args.only or str(r["post_id"]) in args.only.split(",")][args.skip_first:]
    rows = rows[:args.limit] if args.limit else rows
    guard = BudgetGuard.from_env("backtest")
    pool = KeyPool("openai")
    guard.attach_key_pools({"openai": pool})
    pool.activate()
    guard.install()
    for name in ("main", "__main__", "forecasting_tools", "calc_forecast"):  # Actions logs are public
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        asyncio.run(run(rows, guard, pool, args))
    finally:
        guard.write_record({"notes": [f"calculated distributions n={len(rows)}"]})
    print("\n".join(guard.summary_lines()))


if __name__ == "__main__":
    main()
