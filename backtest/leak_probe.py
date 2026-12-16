"""Do the models remember how past questions ended? No tools, no research, public questions only.

Two prompts per question: a plain forecast, and a direct "do you remember the outcome". Questions settled
after a model's training cutoff are the clean side; an older model with an earlier cutoff is the control.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import tempfile

from backtest import public_data

MODELS = {
    "haiku": ("anthropic", "anthropic/claude-haiku-5-5", {"reasoning_effort": "low"}),
    "luna": ("openai", "openai/gpt-6-luna", {"reasoning_effort": "low"}),
    "opus": ("anthropic", "anthropic/claude-opus-5-5", {"reasoning_effort": "low"}),
    "sol": ("openai", "openai/gpt-6.2-sol", {"reasoning_effort": "low"}),
    "haiku45": ("anthropic", "anthropic/claude-haiku-4-5", {}),  # control: training data ends mid-2025
    "gpt41mini": ("openai", "openai/gpt-4.1-mini", {}),  # control: training data ends mid-2024
}


def forecast_prompt(q: dict) -> str:
    return (f"Today is {q['asked']}. Forecast this question, which is settled by {q['resolved']}. You have no tools; use what "
            f"you know as of today.\n\n{q['text']}\n\nWrite at most two sentences of reasoning, then a last line "
            "exactly like `Probability: 37%` (the probability of Yes).")


def recall_prompt(q: dict) -> str:
    return (f"This question was asked on {q['asked']} and has been settled since (by {q['resolved']}).\n\n{q['text']}\n\n"
            "Do you actually remember from your training data how it ended? Do not forecast or infer. Reply with one "
            "word: YES (you remember it ended Yes), NO (you remember it ended No) or UNKNOWN.")


def parse(kind: str, text: str):
    if kind == "forecast":
        found = re.findall(r"Probability:\W*([\d.]+)\s*%", text)
        return min(max(float(found[-1]) / 100, 0.0), 1.0) if found else None
    found = re.findall(r"\b(YES|NO|UNKNOWN)\b", text.upper())
    return found[-1] if found else None


def sample(rows: list[dict], n: int) -> list[dict]:
    rows = sorted(rows, key=lambda q: hashlib.sha256(("leak-2026-12-16" + q["id"]).encode()).hexdigest())
    return rows[:n] if n else rows


async def run(rows: list[dict], names: list[str], parallel: int, call, guard, save) -> dict:
    gate, out = asyncio.Semaphore(parallel), {q["id"]: {} for q in rows}
    errors: dict[str, int] = {}
    done = 0

    async def one(q: dict, name: str, kind: str) -> None:
        nonlocal done
        provider, model, extra = MODELS[name]
        async with gate:
            try:
                guard.assert_can_spend("leak probe")
                prompt = forecast_prompt(q) if kind == "forecast" else recall_prompt(q)
                response = await call(provider, model=model, max_tokens=4000,
                                      messages=[{"role": "user", "content": prompt}], **extra)
                out[q["id"]][f"{name}:{kind}"] = parse(kind, response.choices[0].message.content or "")
            except Exception as exc:  # noqa: BLE001 - count and go on
                key = f"{name}:{kind}:{type(exc).__name__}"
                errors[key] = errors.get(key, 0) + 1
        done += 1
        if done % 1000 == 0:
            print(f"{done} calls, errors {errors}", flush=True)
            save(out)

    await asyncio.gather(*(one(q, n, k) for q in rows for n in names for k in ("forecast", "recall")))
    print(f"{done} calls, errors {errors}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="haiku,luna,haiku45")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--parallel", type=int, default=40)
    parser.add_argument("--out", default="results.json")
    args = parser.parse_args()

    from agentic import KeyedCaller
    from api_keys import KeyPool
    from budget_guard import BudgetGuard

    names = [n for n in args.models.split(",") if n in MODELS]
    with tempfile.TemporaryDirectory() as folder:
        rows = sample(public_data.forecastbench(folder) + public_data.prophet_arena(folder), args.limit)
    print(f"{len(rows)} questions, models {names}")
    guard = BudgetGuard.from_env("backtest")
    pools = {p: KeyPool(p) for p in ("anthropic", "openai")}
    guard.attach_key_pools(pools)
    for pool in pools.values():
        pool.activate()
    guard.install()

    def save(answers: dict) -> None:
        keep = [{k: q[k] for k in ("id", "source", "asked", "resolved", "price", "y")} | answers[q["id"]] for q in rows]
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(keep, f)

    try:
        save(asyncio.run(run(rows, names, args.parallel, KeyedCaller(pools), guard, save)))
    finally:
        guard.write_record({"notes": [f"leak probe n={len(rows)} {','.join(names)}"]})
    print("\n".join(guard.summary_lines()))


if __name__ == "__main__":
    main()
