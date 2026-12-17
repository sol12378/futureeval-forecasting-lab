"""Live comparison without submitting: the GPT pipeline with and without the data desk, same moment, same research.

Uses questions of the running MiniBench round that are closed for forecasting and not resolved yet.
`export` reads them (needs the Metaculus token), `run` forecasts both ways (no Metaculus access),
`score` compares the two once the questions have resolved. Nothing is ever posted.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import time
from datetime import datetime, timezone

from backtest import scoring

FORECASTS = 4
CLAUDE_SECTION = re.compile(r"### Web research \(Claude\)\n(.*?)(?=\n### (?:Web research|News|Web search results|Prediction markets|Official data|"
                            r"Resolution source pages|Follow-up research)|\Z)", re.S)


def claude_section(research: str) -> str:
    found = CLAUDE_SECTION.search(research)
    return found.group(1).strip() if found else ""


def row_from_post(post: dict, research: str = "", posted: str = "") -> dict:
    from backtest.dataset import clean_post

    q = post["question"]
    history = (q.get("my_forecasts") or {}).get("history") or []
    keep = ("type", "options", "scaling", "open_lower_bound", "open_upper_bound", "inbound_outcome_count", "unit", "open_time",
            "scheduled_close_time", "scheduled_resolve_time", "resolution")
    return {"post_id": post["id"], "question_id": q["id"], "title": post.get("title") or q.get("title"), **{k: q.get(k) for k in keep},
            "submitted": history[0].get("forecast_values") if history else None, "post": clean_post(post),
            "claude_research": claude_section(research), "claude_research_at": posted}


def _client():
    from metaculus_bot_review.client import ReviewClient

    return ReviewClient()


def _post(client, post_id: int) -> dict:
    import requests

    client._sleep_between_requests()
    response = requests.get(f"{client.base_url}/posts/{post_id}/", timeout=client.timeout, **client._get_auth_headers())
    response.raise_for_status()
    return response.json()


def export(tournament: str) -> list[dict]:
    from forecasting_tools.helpers.metaculus_client import ApiFilter
    from metaculus_bot_review.report_parsing import split_sections

    client, now = _client(), datetime.now(timezone.utc)
    user_id = client.get_current_user_id()
    found = asyncio.run(client.get_questions_matching_filter(
        ApiFilter(allowed_tournaments=[tournament], allowed_statuses=["closed"]), num_questions=100, error_if_question_target_missed=False))
    rows = []
    for post_id in sorted({q.id_of_post for q in found}):
        post = _post(client, post_id)
        q = post.get("question") or {}
        closes = datetime.fromisoformat(str(q.get("scheduled_close_time")).replace("Z", "+00:00"))
        if q.get("resolution") or closes > now:
            continue  # never touch a question that can still be forecast
        comments = [client.get_comment(c.id) if c.is_text_archived else c for private in (True, False)
                    for c in client.get_own_comments(post_id=post_id, is_private=private, user_id=user_id)]
        comments = sorted((c for c in comments if "RESEARCH" in c.text), key=lambda c: c.created_at)
        research = split_sections(comments[0].text).get("research", "") if comments else ""
        rows.append(row_from_post(post, research, str(comments[0].created_at) if comments else ""))
    return rows


def to_native(question, value):
    """Prediction of the live bot -> probability, option list or CDF."""
    if hasattr(value, "predicted_options"):
        by_name = {o.option_name: o.probability for o in value.predicted_options}
        return [by_name[o] for o in question.options]
    if hasattr(value, "get_cdf"):
        return [p.percentile for p in value.get_cdf()]
    return float(value)


async def run(rows: list[dict], bot, guard, pool, args) -> list[dict]:
    import agentic
    import data_desk
    from backtest.run import as_question

    gate, finished, started = asyncio.Semaphore(args.parallel), [], time.time()

    async def team(question, research: str) -> list:
        got = await asyncio.gather(*(bot._make_prediction(question, research) for _ in range(FORECASTS)), return_exceptions=True)
        good = [to_native(question, p.prediction_value) for p in got if not isinstance(p, BaseException)]
        if len(good) < FORECASTS - 1:
            raise RuntimeError("too few forecasts")
        return good

    async def attempt(row: dict) -> dict:
        out = {k: v for k, v in row.items() if k != "post"}
        try:
            guard.assert_can_spend("shadow question")
            question = as_question(row)
            bot._note_pads.append(await bot._initialize_notepad(question))
            before = guard.run_total()
            out["at"] = datetime.now(timezone.utc).isoformat()
            fresh, desk = await asyncio.gather(bot.run_research(question), data_desk.investigate(agentic._question_block(question), args.effort, pool))
            earlier = (f"## Web research (Claude), written {row['claude_research_at'][:16]} UTC\n{row['claude_research']}\n\n"
                       if row.get("claude_research") else "")
            base = earlier + fresh
            out.update(research=base, desk=desk.__dict__)
            if not desk.text:
                raise RuntimeError(f"data desk: {desk.error}")
            out["base"], out["with_desk"] = await asyncio.gather(
                team(question, base), team(question, f"## {data_desk.TITLE}\n{desk.text}\n\n{base}"))
            out["spend_seen"] = round(guard.run_total() - before, 4)  # exact only when run one at a time
        except Exception as exc:  # noqa: BLE001 - record and go on with the other questions
            out["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        return out

    async def one(row: dict) -> None:
        async with gate:
            result = await attempt(row)
        finished.append(result)
        # Public log: no forecasts here.
        print(f"[{(time.time() - started) / 60:.1f} min] {len(finished)}/{len(rows)} post {row['post_id']} {result.get('error', 'ok')} "
              f"desk ${result.get('desk', {}).get('cost', 0):.2f}, run ${guard.run_total():.2f}", flush=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(finished, f, ensure_ascii=False)

    await asyncio.gather(*(one(r) for r in rows))
    return finished


def build_bot(pools: dict, guard):
    from forecast_config import build_llm_config, research_sources
    from main import GuardedBot

    bot = GuardedBot(research_reports_per_question=1, predictions_per_research_report=FORECASTS, use_research_summary_to_forecast=False,
                     publish_reports_to_metaculus=False, folder_to_save_reports_to=None, skip_previously_forecasted_questions=False,
                     enable_summarize_research=False, llms=build_llm_config(key_pools=pools))
    bot.budget_guard, bot.forecaster_plan, bot.gap_fill, bot.extra_claude_passes = guard, ("gpt",), True, 0
    bot.research_sources = tuple(s for s in research_sources() if s not in ("claude_web", "asknews"))
    return bot


def compare(rows: list[dict]) -> dict:
    """Points per question of each variant against the base arm, on resolved questions."""
    import numpy as np

    import calc_forecast
    from agentic import normalise

    def middle(row, forecasts):
        stacked = np.median(np.array(forecasts, dtype=float), axis=0)
        return float(stacked) if row["type"] == "binary" else normalise(stacked.tolist()) if row["type"] == "multiple_choice" else stacked.tolist()

    gains: dict[str, dict[int, float]] = {"with_desk": {}, "mix": {}, "calc_mix": {}, "calc_alone": {}, "calc_mix_vs_submitted": {}}
    for row in rows:
        if not row.get("with_desk") or not row.get("resolution") or row["resolution"] in ("annulled", "ambiguous"):
            continue
        base, desk = middle(row, row["base"]), middle(row, row["with_desk"])
        gains["with_desk"][row["post_id"]] = scoring.delta(row, desk, base)
        gains["mix"][row["post_id"]] = scoring.delta(row, middle(row, row["base"] + row["with_desk"]), base)
        if "calc" in row:  # no calculation = forecast unchanged = 0 points
            calculated = row["calc"].get("cdf")
            for name, old, weight in (("calc_mix", base, calc_forecast.WEIGHT), ("calc_alone", base, 1.0),
                                      ("calc_mix_vs_submitted", row.get("submitted"), calc_forecast.WEIGHT)):
                if old:
                    gains[name][row["post_id"]] = scoring.delta(row, calc_forecast.mix(old, calculated, weight), old) if calculated else 0.0
    return gains


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["export", "run", "score"])
    parser.add_argument("--tournament", default="minibench")
    parser.add_argument("--questions", default="shadow_questions.json")
    parser.add_argument("--only", default="")
    parser.add_argument("--skip", default="", help="comma list of post ids already done")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample", type=int, default=0, help="seeded random choice of this many questions")
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--out", default="results.json")
    args = parser.parse_args()
    ids = lambda text: {int(x) for x in text.split(",") if x.strip()}  # noqa: E731

    if args.step == "export":
        rows = export(args.tournament)
        with open(args.questions, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False)
        print(f"{len(rows)} closed, unresolved questions; with Claude research {sum(bool(r['claude_research']) for r in rows)}; "
              f"types { {t: sum(r['type'] == t for r in rows) for t in {r['type'] for r in rows}} }; "
              f"resolve {min(r['scheduled_resolve_time'] for r in rows)} to {max(r['scheduled_resolve_time'] for r in rows)}")
        return
    with open(args.questions, encoding="utf-8") as f:
        rows = json.load(f)
    if args.step == "score":
        client = _client()
        for row in rows:
            row["resolution"] = (_post(client, row["post_id"]).get("question") or {}).get("resolution")
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False)
        for name, gain in compare(rows).items():
            print(name, scoring.summary(list(gain.values())) if gain else "nothing resolved yet")
        return

    from api_keys import KeyPool
    from budget_guard import BudgetGuard

    assert os.environ.get("METACULUS_TOKEN") == "none", "the run step must not hold a real Metaculus token"
    rows = sorted((r for r in rows if (not args.only or r["post_id"] in ids(args.only)) and r["post_id"] not in ids(args.skip)),
                  key=lambda r: r["question_id"])
    if args.sample:  # fixed random order, chosen before any outcome is known
        rows = sorted(rows, key=lambda r: hashlib.sha256(f"shadow-2026-12-16:{r['post_id']}".encode()).hexdigest())[:args.sample]
    rows = rows[:args.limit] if args.limit else rows
    guard = BudgetGuard.from_env("backtest")
    pools = {p: KeyPool(p) for p in ("anthropic", "openai")}
    guard.attach_key_pools(pools)
    for pool in pools.values():
        pool.activate()
    guard.install()
    for name in ("main", "__main__", "forecasting_tools"):  # Actions logs are public
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        done = asyncio.run(run(rows, build_bot(pools, guard), guard, pools["openai"], args))
    finally:
        guard.write_record({"notes": [f"shadow comparison n={len(rows)}"]})
    print(f"{sum('error' not in r for r in done)} of {len(done)} complete")
    print("\n".join(guard.summary_lines()))


if __name__ == "__main__":
    main()
