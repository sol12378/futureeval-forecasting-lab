"""Build the backtest set from the bot's own resolved questions (read-only, no LLM calls).

Each row holds the question as published, the research the bot had when it forecast (taken from
the report it posted at that moment, so it cannot contain the outcome), the forecast that was
scored, and the resolution. The train / valid / test split is fixed here, by a seeded hash and
before any new method is run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re

import method_record

SPLIT_SEED = "futureeval-v2-2026-12-16"
# Questions whose outcome and other bots' reasoning were already studied by hand: train only.
SEEN = {46837, 46895, 46890, 46896}
TRAIN_SHARE, VALID_SHARE = 0.28, 0.28
STOP = set("the a an of in on by will be is as at to for and or what which how many much between from with its it "
           "than more before after during december november 2026 2027 have has do does did".split())


def title_tokens(title: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", title.lower()) if w not in STOP}


def group_similar(titles: dict[int, str], threshold: float = 0.5) -> dict[int, int]:
    """Near-duplicate questions share a group, so they never straddle two splits."""
    parent = {k: k for k in titles}

    def find(k: int) -> int:
        while parent[k] != k:
            k = parent[k]
        return k

    ids = sorted(titles)
    tokens = {k: title_tokens(titles[k]) for k in ids}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            union = tokens[a] | tokens[b]
            if union and len(tokens[a] & tokens[b]) / len(union) >= threshold:
                parent[find(b)] = find(a)
    return {k: find(k) for k in ids}


def assign_splits(rows: list[dict]) -> dict[int, str]:
    """Stratified by broad question type; seeded hash order; groups kept whole."""
    groups = group_similar({r["question_id"]: r["title"] for r in rows})
    members: dict[int, list[dict]] = {}
    for r in rows:
        members.setdefault(groups[r["question_id"]], []).append(r)
    strata: dict[str, list[int]] = {}
    out: dict[int, str] = {}
    for gid, rs in members.items():
        if any(r["post_id"] in SEEN for r in rs):
            out.update({r["question_id"]: "train" for r in rs})
        kind = "continuous" if rs[0]["type"] in ("numeric", "discrete", "date") else "categorical"
        strata.setdefault(kind, []).append(gid)
    for gids in strata.values():
        total = sum(len(members[g]) for g in gids)
        counts = {s: sum(len(members[g]) for g in gids if out.get(members[g][0]["question_id"]) == s)
                  for s in ("train", "valid")}
        order = sorted(gids, key=lambda g: hashlib.sha256(f"{SPLIT_SEED}:{g}".encode()).hexdigest())
        for g in order:
            if members[g][0]["question_id"] in out:
                continue
            split = ("train" if counts["train"] < TRAIN_SHARE * total
                     else "valid" if counts["valid"] < VALID_SHARE * total else "test")
            if split in counts:
                counts[split] += len(members[g])
            out.update({r["question_id"]: split for r in members[g]})
    return out


def clean_post(post: dict) -> dict:
    """The post as published: no aggregate forecasts, scores, resolution or our own forecasts."""
    post = {k: v for k, v in post.items() if k not in ("comment_count", "vote", "forecasts_count", "nr_forecasters")}
    hidden = ("aggregations", "my_forecasts", "resolution", "actual_resolve_time", "resolution_set_time")
    post["question"] = {k: v for k, v in post["question"].items() if k not in hidden}
    return post


def build(days: int, details_from: str = "") -> list[dict]:
    """`details_from` (ISO date): questions scored before it are returned with their score only, without reading them one by one."""
    import requests
    from metaculus_bot_review.client import ReviewClient
    from metaculus_bot_review.outcomes import get_recently_resolved_outcomes
    from metaculus_bot_review.report_parsing import split_sections

    client = ReviewClient()
    user_id = client.get_current_user_id()
    rows = []
    for o in get_recently_resolved_outcomes(days, client):
        if not (o.forecasted and o.scores and o.scores.spot_peer_score is not None and o.resolution):
            continue
        if details_from and str(o.spot_scoring_time)[:10] < details_from:
            rows.append({"post_id": o.post_id, "question_id": o.question_id, "title": o.title, "type": "", "project": o.project_slug,
                         "resolution": str(o.resolution), "research": "", "scores": o.scores.model_dump(mode="json"), "record": None})
            continue
        client._sleep_between_requests()
        response = requests.get(f"{client.base_url}/posts/{o.post_id}/", timeout=client.timeout, **client._get_auth_headers())
        response.raise_for_status()
        post = response.json()
        q = post.get("question") or {}
        if q.get("id") != o.question_id:
            continue  # group / conditional questions are not in these tournaments today
        comments = [client.get_comment(c.id) if c.is_text_archived else c for private in (True, False)
                    for c in client.get_own_comments(post_id=o.post_id, is_private=private, user_id=user_id)]
        comments = [c for c in comments if "RESEARCH" in c.text]
        if not comments:
            continue
        comment, latest = min(comments, key=lambda c: c.created_at), max(comments, key=lambda c: c.created_at)
        mine = q.get("my_forecasts") or {}
        history = mine.get("history") or [mine.get("latest") or {}]
        rows.append({
            "post_id": o.post_id, "question_id": o.question_id, "title": o.title, "type": q.get("type"),
            "project": o.project_slug,
            "description": q.get("description") or "", "resolution_criteria": q.get("resolution_criteria") or "",
            "fine_print": q.get("fine_print") or "", "options": q.get("options"), "scaling": q.get("scaling"),
            "open_lower_bound": q.get("open_lower_bound"), "open_upper_bound": q.get("open_upper_bound"),
            "inbound_outcome_count": q.get("inbound_outcome_count"), "unit": q.get("unit"),
            "open_time": q.get("open_time"), "scheduled_close_time": q.get("scheduled_close_time"),
            "scheduled_resolve_time": q.get("scheduled_resolve_time"),
            "spot_scoring_time": str(o.spot_scoring_time), "asof": str(comment.created_at),
            "resolution": q.get("resolution"), "forecast_values": history[0].get("forecast_values"),
            "standing_values": history[-1].get("forecast_values"), "record": method_record.parse(latest.text),
            "n_forecast_versions": len(history), "scores": o.scores.model_dump(mode="json"),
            "post": clean_post(post),
            "research": split_sections(comment.text).get("research", ""), "comment": comment.text,
        })
    splits = assign_splits(rows)
    for r in rows:
        r["split"] = splits[r["question_id"]]
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--out", default="dataset.json")
    args = parser.parse_args()
    data = build(args.days)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    counts: dict[str, int] = {}
    for r in data:
        counts[r["split"]] = counts.get(r["split"], 0) + 1
    print(f"{len(data)} questions; splits {counts}; empty research: {sum(len(r['research']) < 500 for r in data)}")
