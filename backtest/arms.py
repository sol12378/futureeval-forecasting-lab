"""Forecasting procedures under comparison. A procedure is a prompt; which LLM answers it is a setting.

The list is fixed before anything is scored. "live" is the prompt the bot uses today.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import tempfile

from backtest import leak_probe

# name -> (provider, model, parameters). Adding a model here is all it takes to learn and test on it.
LLMS = {
    "haiku": ("anthropic", "anthropic/claude-haiku-5-5", {"reasoning_effort": "low"}),
    "luna": ("openai", "openai/gpt-6-luna", {"reasoning_effort": "low"}),
    "opus": ("anthropic", "anthropic/claude-opus-5-5", {"reasoning_effort": "high"}),
    "sol": ("openai", "openai/gpt-6.2-sol", {"reasoning_effort": "high"}),
    "swe-flash": ("devin", "swe-2-flash-medium", {}),  # free, runs locally through the Devin CLI
}

FINAL = 'The last thing you write is your final answer as: "Probability: ZZ%", 0-100'

LIVE_STEPS = """Before answering you write:
(a) The time left until the outcome to the question is known.
(b) The status quo outcome if nothing changed.
(c) A brief description of a scenario that results in a No outcome.
(d) A brief description of a scenario that results in a Yes outcome.

You write your rationale remembering that good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time."""

STEPS = {
    "live": LIVE_STEPS,
    "live2": LIVE_STEPS,  # the same prompt again: measures how much a repeat differs
    "base_rate": """Work in this order:
(a) Outside view: name the closest reference class, count how often such events ended Yes, and write that rate as a number.
(b) List each piece of evidence specific to this case. For each, say which way it moves the odds and roughly by what factor.
(c) Apply the factors to the starting odds one after another and write the resulting probability.
(d) If evidence items repeat the same underlying fact, count it once and correct the result.""",
    "belief": """Keep a written belief state:
(a) Facts already settled that bear on the resolution rule, each with its date.
(b) What is still open, and what would have to happen before the deadline for Yes.
(c) Evidence for Yes and for No, each marked strong, medium or weak.
(d) A first probability. Then ask whether the evidence would convince a sceptic who knows how often such news comes to nothing, and revise.""",
    "opposite": """Work in this order:
(a) A first probability with a one-line reason.
(b) Assume that forecast turned out badly wrong. Write the two most likely reasons.
(c) Re-read the exact resolution rule for a technicality that decides it.
(d) A final probability that takes (b) and (c) into account.""",
    "plain": "Think it through in your own way, briefly.",
    "market": LIVE_STEPS + """

A prediction market on exactly this question currently gives {price:.0%} for Yes. Treat it as one well-informed opinion: say what it may know that you do not, and move away from it only for a concrete reason.""",
}


def prompt(q: dict, arm: str) -> str:
    if arm == "recall":  # asks whether the model remembers the outcome; needed before learning from old questions
        return leak_probe.recall_prompt(q)
    research = q["research"] or "(no research available)"
    return (f"You are a professional forecaster.\n\nQuestion (asked on {q['asked']}, settled by {q['resolved']}):\n{q['text']}\n\n"
            f"Your research assistant says:\n{research}\n\nToday is {q['asked']}. Use only what can be known today.\n\n"
            f"{STEPS[arm].format(price=q['price'])}\n\n{FINAL}")


def parse(text: str) -> float | None:
    found = re.findall(r"Probability:\W*([\d.]+)\s*%", text or "")
    return min(max(float(found[-1]) / 100, 0.0), 1.0) if found else None


def pool(folder: str, splits: set[str], pre: int) -> list[dict]:
    from backtest import folds, public_data

    rows = folds.assign(public_data.forecastbench(folder) + public_data.prophet_arena(folder))
    order = lambda r: hashlib.sha256(("arms" + r["id"]).encode()).hexdigest()  # noqa: E731
    early = sorted((r for r in rows if r["split"] == "pre" and r["resolved"] >= "2025-10-01"), key=order)[:pre]
    return early + sorted((r for r in rows if r["split"] in splits), key=order)


async def run(rows, llms, arms, parallel, call, guard, save) -> dict:
    gate, out, errors = asyncio.Semaphore(parallel), {q["id"]: {} for q in rows}, {}
    done = 0

    async def one(q: dict, name: str, arm: str) -> None:
        nonlocal done
        provider, model, extra = LLMS[name]
        async with gate:
            try:
                guard.assert_can_spend("procedure test")
                response = await call(provider, model=model, max_tokens=8000,
                                      messages=[{"role": "user", "content": prompt(q, arm)}], **extra)
                text = response.choices[0].message.content
                out[q["id"]][f"{name}:{arm}"] = leak_probe.parse("recall", text or "") if arm == "recall" else parse(text)
            except Exception as exc:  # noqa: BLE001 - count and go on
                key = f"{name}:{arm}:{type(exc).__name__}"
                errors[key] = errors.get(key, 0) + 1
        done += 1
        if done % 1000 == 0:
            print(f"{done} calls, errors {errors}", flush=True)
            save(out)

    await asyncio.gather(*(one(q, n, a) for q in rows for n in llms for a in arms))
    print(f"{done} calls, errors {errors}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llms", required=True)
    parser.add_argument("--arms", default=",".join(STEPS))
    parser.add_argument("--splits", default="cv", help="cv, or ONE sealed block (T1, T2, T3) for the final check of a loop")
    parser.add_argument("--pre", type=int, default=900)
    parser.add_argument("--only", default="", help="id prefix, e.g. pa: to redo one dataset")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--parallel", type=int, default=60)
    parser.add_argument("--out", default="results.json")
    args = parser.parse_args()
    splits = set(args.splits.split(","))
    if splits != {"cv"} and (len(splits) != 1 or not splits <= {"T1", "T2", "T3"}):
        raise SystemExit("open one sealed block at a time")

    from agentic import KeyedCaller
    from api_keys import KeyPool
    from budget_guard import BudgetGuard

    with tempfile.TemporaryDirectory() as folder:
        rows = pool(folder, splits, args.pre if splits == {"cv"} else 0)
    rows = [r for r in rows if r["id"].startswith(args.only)]
    rows = rows[-args.limit:] if args.limit else rows
    llms, arms = args.llms.split(","), args.arms.split(",")
    print(f"{len(rows)} questions, {llms}, {arms}, splits {sorted(splits)}")
    guard = BudgetGuard.from_env("backtest")
    pools = {p: KeyPool(p) for p in ("anthropic", "openai")}
    guard.attach_key_pools(pools)
    for key_pool in pools.values():
        key_pool.activate()
    guard.install()

    def save(answers: dict) -> None:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(answers, f)

    try:
        save(asyncio.run(run(rows, llms, arms, args.parallel, KeyedCaller(pools), guard, save)))
    finally:
        guard.write_record({"notes": [f"arms n={len(rows)} {args.llms} {args.arms} {args.splits}"]})
    print("\n".join(guard.summary_lines()))


if __name__ == "__main__":
    main()
