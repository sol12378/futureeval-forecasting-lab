"""Replay a method on one split of the resolved-question dataset and score it against what we submitted.

The agents get only: the question as published, the research stored at forecast time, and tools
that return data as it stood at that moment. Costs go through the normal budget guard and ledger.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from datetime import datetime, timezone

from backtest import scoring


def load(path: str, split: str, limit: int, only: set[int]) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [r for r in json.load(f) if r["split"] == split]
    rows = [r for r in rows if not only or r["post_id"] in only]
    rows.sort(key=lambda r: r["question_id"])
    return rows[:limit] if limit else rows


def as_question(row: dict):
    from forecasting_tools.data_models.data_organizer import DataOrganizer

    return DataOrganizer.get_question_from_post_json(row["post"])


def check_scoring(rows: list[dict]) -> str:
    """Our baseline score must reproduce Metaculus' published one, or the deltas mean nothing."""
    gaps = [abs(scoring.baseline_score(r, r["forecast_values"]) - r["scores"]["spot_baseline_score"]) for r in rows
            if r["n_forecast_versions"] == 1 and r["scores"].get("spot_baseline_score") is not None]
    return f"scoring check: {len(gaps)} questions, largest gap to Metaculus' own score {max(gaps or [0]):.2f} points"


async def replay(rows: list[dict], args, guard, call) -> list[dict]:
    import agentic

    specs = agentic.parse_specs(args.agents)
    referee = agentic.parse_specs(args.referee)[0] if args.referee else None
    gate = asyncio.Semaphore(args.parallel)

    started, finished = time.time(), []

    async def one(row: dict) -> dict:
        result = await attempt(row)
        finished.append(result)
        print(f"[{(time.time() - started) / 60:.1f} min] {len(finished)}/{len(rows)} post {row['post_id']} "
              f"{result.get('error') or result['method']} ${result.get('cost', 0):.2f}", flush=True)
        with open(args.out, "w", encoding="utf-8") as f:  # keep what is paid for if the job is cut short
            json.dump({"args": vars(args), "results": finished}, f, ensure_ascii=False)
        return result

    async def attempt(row: dict) -> dict:
        async with gate:
            out = {k: row[k] for k in ("post_id", "question_id", "title", "type", "project", "asof", "resolution", "split")}
            out["old_spot_peer"] = row["scores"]["spot_peer_score"]
            try:
                guard.assert_can_spend("backtest question")
                question = as_question(row)
                asof = datetime.fromisoformat(row["asof"]).astimezone(timezone.utc)
                team = await agentic.forecast_question(question, row["research"], specs, referee, call, asof,
                                                       use_tools=not args.no_tools)
            except Exception as exc:  # noqa: BLE001 - record and go on with the other questions
                return {**out, "error": type(exc).__name__, "detail": str(exc)[:300]}
            old = row["forecast_values"]
            agents = []
            for a in [*team.agents, *([team.referee] if team.referee else [])]:
                agents.append({"spec": a.spec, "cost": round(a.cost, 4), "rounds": a.rounds, "tools": a.tools,
                               "error": a.error, "detail": a.detail, "rationale": a.rationale, "forecast": a.forecast,
                               "delta": None if a.forecast is None else scoring.delta(row, a.forecast, old)})
            good = [a.forecast for a in team.agents if a.forecast is not None]
            variants = {
                "final": team.final,
                "median": agentic.combine(question, good),
                "mean": agentic.combine(question, good, "mean"),
                "old+final": agentic.combine(question, [_native(row, old), team.final], "mean"),
            }
            return {**out, "method": team.method, "agents": agents, "has_referee": team.referee is not None,
                    "cost": round(sum(a["cost"] for a in agents), 4), "final": team.final,
                    "deltas": {k: scoring.delta(row, v, old) for k, v in variants.items()}}

    return list(await asyncio.gather(*(one(r) for r in rows)))


def _native(row: dict, values):
    """Metaculus forecast_values -> the shape agentic uses (binary: one probability)."""
    return values[-1] if row["type"] == "binary" else values


def report(results: list[dict]) -> str:
    done = [r for r in results if "deltas" in r]
    lines = [f"questions: {len(done)} scored, {len(results) - len(done)} failed "
             f"{sorted({r['error'] for r in results if 'error' in r})}"]
    if not done:
        return "\n".join(lines)
    lines.append(f"cost: ${sum(r['cost'] for r in done):.2f} total, ${sum(r['cost'] for r in done) / len(done):.2f} per question")
    lines.append("change in spot peer score per question vs what we submitted:")
    for name in done[0]["deltas"]:
        lines.append(f"  {name:10s} {scoring.summary([r['deltas'][name] for r in done])}")
    for label, kinds in (("yes/no + choice", ("binary", "multiple_choice")), ("numeric", scoring.CONTINUOUS)):
        lines.append(f"  final, {label}: {scoring.summary([r['deltas']['final'] for r in done if r['type'] in kinds])}")
    singles: dict[str, list[float]] = {}
    costs: dict[str, list[float]] = {}
    errors: dict[str, int] = {}
    for r in done:
        for i, a in enumerate(r["agents"]):
            name = f"{i + 1}:{a['spec']}" + (" referee" if r["has_referee"] and i == len(r["agents"]) - 1 else "")
            costs.setdefault(name, []).append(a["cost"])
            if a["delta"] is not None:
                singles.setdefault(name, []).append(a["delta"])
            if a["error"]:
                errors[f"{name} {a['error']}"] = errors.get(f"{name} {a['error']}", 0) + 1
    for name, values in singles.items():
        lines.append(f"  alone {name}: {scoring.summary(values)} avg cost ${sum(costs[name]) / len(costs[name]):.2f}")
    tools: dict[str, list[int]] = {}
    for r in done:
        for a in r["agents"]:
            for t in a["tools"]:
                entry = tools.setdefault(t["tool"], [0, 0])
                entry[0] += 1
                entry[1] += t["ok"]
    lines.append("tool calls (ok/total): " + ", ".join(f"{k} {v[1]}/{v[0]}" for k, v in sorted(tools.items())))
    lines.append(f"methods: { {m: sum(r['method'] == m for r in done) for m in {r['method'] for r in done}} }; agent errors: {errors}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset.json")
    parser.add_argument("--split", choices=["train", "valid", "test"], required=True)
    parser.add_argument("--agents", default="opus:high,opus:high,fable:high,gpt:high")
    parser.add_argument("--referee", default="opus:high")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only", default="", help="comma list of post ids")
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--no-tools", action="store_true")
    parser.add_argument("--out", default="results.json")
    args = parser.parse_args()

    from api_keys import KeyPool
    from agentic import KeyedCaller
    from budget_guard import BudgetGuard

    rows = load(args.dataset, args.split, args.limit, {int(x) for x in args.only.split(",") if x.strip()})
    print(f"split={args.split} n={len(rows)} agents={args.agents} referee={args.referee} tools={not args.no_tools}")
    print(check_scoring(rows))
    guard = BudgetGuard.from_env("backtest")
    pools = {p: KeyPool(p) for p in ("anthropic", "openai")}
    guard.attach_key_pools(pools)
    for pool in pools.values():
        pool.activate()
    guard.install()
    print("\n".join(guard.summary_lines()))
    try:
        results = asyncio.run(replay(rows, args, guard, KeyedCaller(pools)))
    finally:
        guard.write_record({"notes": [f"backtest {args.split} n={len(rows)} {args.agents} ref={args.referee}"]})
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "results": results}, f, ensure_ascii=False)
    text = report(results)
    print(text)
    print("\n".join(guard.summary_lines()))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(f"### {args.split}: {args.agents} / {args.referee}\n```\n{text}\n```\n")


if __name__ == "__main__":
    main()
