"""Did the new method help? Scores every variant the live bot recorded, on the same resolved questions.

Each question's private comment holds the forecast of every method (method_record.py). The peer score of a variant is
our published peer score plus the exact difference between the variant and the submitted forecast (scoring.delta), so
the methods are compared on identical questions at the identical moment. No LLM calls, nothing is posted, and only
resolved questions are read.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics

import agentic
from backtest import scoring

BASELINE = "classic"
# Fixed on 2027-01-02, before the first question with both methods was forecast.
MIN_QUESTIONS, MIN_GAIN, MIN_CONFIDENCE = 60, 2.0, 0.80
RECORDS_FROM = "2027-01-03"  # the agents got their current instructions (live_agents.AGENT_METHOD) the evening before
MAIN = ("submitted", "classic", "team", "agents_median", "referee", "classic_claude", "classic_gpt")


def usable(rows: list[dict]) -> list[dict]:
    """Resolved questions with a record of several methods and a published score."""
    return [r for r in rows if r.get("record") and r["scores"].get("spot_peer_score") is not None
            and r.get("resolution") not in (None, "annulled", "ambiguous") and r["record"]["variants"].get("submitted") is not None]


def peer_scores(row: dict) -> dict[str, float]:
    variants = row["record"]["variants"]
    return {name: row["scores"]["spot_peer_score"] + scoring.delta(row, forecast, variants["submitted"])
            for name, forecast in variants.items() if forecast is not None}


def mismatch(row: dict) -> bool:
    """The recorded submission must be the one Metaculus scored, or the differences mean nothing."""
    ours, theirs = row["record"]["variants"]["submitted"], row.get("standing_values")
    if not theirs:
        return False
    if row["type"] == "binary":
        return abs(float(ours) - float(theirs[-1])) > 0.002
    return len(ours) != len(theirs) or max(abs(a - b) for a, b in zip(ours, theirs)) > 0.002


def inside_80(row: dict, cdf: list[float]) -> bool:
    """Did the outcome fall between the forecast's 10th and 90th percentile?"""
    below = scoring.cumulative(row, cdf)
    return 0.1 <= below <= 0.9


def verdict(gains: list[float]) -> str:
    if len(gains) < MIN_QUESTIONS:
        return f"判定前（{len(gains)}/{MIN_QUESTIONS}問）: 平均案のまま続ける"
    s = scoring.summary(gains)
    if s["mean"] >= MIN_GAIN and s["p_better"] >= MIN_CONFIDENCE:
        return "採用: 新方式だけを提出する（SUBMIT_METHOD=team）"
    if s["mean"] < 0:
        return "不採用: 旧方式に戻す（SUBMIT_METHOD=classic、AGENT_TEAM=off）"
    return "中間: 平均案を続け、次の60問で再判定"


def table(groups: dict[str, list[dict]], names: list[str]) -> list[str]:
    lines = ["| 区分 | 手法 | 問 | 平均ピアスコア | 旧方式との差 | 差の90%区間 | 上回る確率 |", "|---|---|---|---|---|---|---|"]
    for label, rows in groups.items():
        scored = [peer_scores(r) for r in rows]
        for name in names:
            values = [s[name] for s in scored if name in s]
            if not values:
                continue
            gains = [s[name] - s[BASELINE] for s in scored if name in s and BASELINE in s]
            s = scoring.summary(gains)
            diff = "-" if name == BASELINE or not gains else f"{s['mean']:+.1f} | {s['ci90'][0]:+.1f}〜{s['ci90'][1]:+.1f} | {s['p_better']:.0%}"
            lines.append(f"| {label} | {name} | {len(values)} | {statistics.fmean(values):.1f} | {diff if diff != '-' else '- | - | -'} |")
    return lines


def _median(row: dict, forecasts: list):
    if row["type"] == "binary":
        return statistics.median(forecasts)
    middle = [statistics.median(values) for values in zip(*forecasts)]
    return agentic.normalise(middle) if row["type"] == "multiple_choice" else middle


def head_count(rows: list[dict]) -> dict[int, tuple[int, float]]:
    """Would fewer agents do? For each smaller team: (questions, mean score against the whole team).

    Every possible smaller team is scored, so the result does not hang on which agent happened to be left out.
    """
    gains: dict[int, list[float]] = {}
    for row in rows:
        variants = row["record"]["variants"]
        agents = [v for name, v in variants.items() if name.startswith(("claude_agent", "gpt_agent")) and v is not None]
        whole = _median(row, agents) if len(agents) > 1 else None
        for size in range(1, len(agents)):
            teams = itertools.combinations(agents, size)
            gains.setdefault(size, []).append(statistics.fmean(scoring.delta(row, _median(row, list(team)), whole) for team in teams))
    return {size: (len(values), statistics.fmean(values)) for size, values in sorted(gains.items())}


def report(rows: list[dict]) -> str:
    good = [r for r in usable(rows) if not mismatch(r)]
    skipped = len(usable(rows)) - len(good)
    old = [r["scores"]["spot_peer_score"] for r in rows if not r.get("record") and r["scores"].get("spot_peer_score") is not None]
    lines = ["# 手法ごとの実測スコア", "", f"採点済み {len(rows)}問、うち両方式の記録あり {len(good)}問（記録と提出の不一致で除外 {skipped}問）。"]
    if old:
        lines.append(f"記録を始める前の {len(old)}問の平均ピアスコア: {statistics.fmean(old):.1f}")
    if not good:
        return "\n".join([*lines, "", "両方式の記録がある問題はまだ採点されていません。"])
    scored = [peer_scores(r) for r in good]
    both = [s["team"] - s[BASELINE] for s in scored if "team" in s and BASELINE in s]
    lines += ["", f"**判定: {verdict(both)}**", f"基準（2027年1月2日に固定）: {MIN_QUESTIONS}問以上、平均 +{MIN_GAIN:g}点以上、上回る確率 {MIN_CONFIDENCE:.0%}以上", ""]
    groups = {"全体": good}
    for key in ("project", "type"):
        for value in sorted({str(r.get(key)) for r in good}):
            groups[value] = [r for r in good if str(r.get(key)) == value]
    agents = sorted({n for s in scored for n in s if n.startswith(("claude_agent", "gpt_agent"))})
    lines += table({"全体": good}, [*MAIN, *agents]) + ["", "## 大会・形式別", ""]
    lines += table({k: v for k, v in groups.items() if k != "全体"}, ["submitted", "classic", "team"])
    lines += ["", "## 幅の当たり具合（数値・日付の問題で、答えが10〜90%の幅に入った割合。80%が理想）", ""]
    for name in ("submitted", "classic", "team"):
        hits = [inside_80(r, r["record"]["variants"][name]) for r in good
                if r["type"] in scoring.CONTINUOUS and r["record"]["variants"].get(name)]
        if hits:
            lines.append(f"- {name}: {sum(hits) / len(hits):.0%}（{len(hits)}問）")
    lines += ["", "## エージェントの費用と失敗", ""]
    runs: dict[str, list[dict]] = {}
    for r in good:
        for a in r["record"].get("agents") or []:
            runs.setdefault(a["name"], []).append(a)
    for name, entries in sorted(runs.items()):
        lines.append(f"- {name}: 平均 ${statistics.fmean(e['cost'] for e in entries):.2f}、失敗 {sum(bool(e.get('error')) for e in entries)}/{len(entries)}回")
    sizes = head_count(good)
    if sizes:
        lines += ["", "## 調査エージェントの人数（全員の中央値との差。0に近ければ減らしても同じ）", ""]
        lines += [f"- {size}人: {gain:+.1f}点（{n}問）" for size, (n, gain) in sizes.items()]
    worst = sorted(zip(scored, good), key=lambda x: x[0]["submitted"])[:8]
    lines += ["", "## 失点の大きい問題（次の改善の材料）", ""]
    lines += [f"- {s['submitted']:.0f}点（旧 {s.get('classic', float('nan')):.0f}、新 {s.get('team', float('nan')):.0f}）{r['title'][:110]}" for s, r in worst]
    return "\n".join(lines)


def check_post(post_id: int) -> str:
    """Can the record be read back from our private comment? Prints names only, never a forecast."""
    import method_record
    from metaculus_bot_review.client import ReviewClient

    client = ReviewClient()
    user_id = client.get_current_user_id()
    private = [client.get_comment(c.id) if c.is_text_archived else c for c in client.get_own_comments(post_id=post_id, is_private=True, user_id=user_id)]
    public = client.get_own_comments(post_id=post_id, is_private=False, user_id=user_id)
    found = [r for c in private if (r := method_record.parse(c.text))]
    leaked = sum(method_record.parse(c.text) is not None for c in public)
    names = sorted(found[0]["variants"]) if found else []
    views = {name: sorted(v) for name, v in ((found[0].get("views") or {}) if found else {}).items()}
    return (f"post {post_id}: {len(private)} private comment(s), {len(found)} with a record, {leaked} record(s) in public comments; variants {names}; "
            f"agents {found[0].get('agent_method') if found else None}, partial forecasts {views}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-post", type=int, default=0)
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--dataset", default="", help="read this dataset.json instead of Metaculus")
    parser.add_argument("--out", default="method_scores.json")
    args = parser.parse_args()
    if args.check_post:
        print(check_post(args.check_post))
        return
    if args.dataset:
        with open(args.dataset, encoding="utf-8") as f:
            rows = json.load(f)
    else:
        from backtest.dataset import build

        rows = build(args.days, RECORDS_FROM)
    text = report(rows)
    print(text)
    keep = [{k: r.get(k) for k in ("post_id", "question_id", "title", "type", "project", "asof", "resolution")} |
            {"peer": {n: round(v, 2) for n, v in peer_scores(r).items()}, "agents": r["record"].get("agents"), "models": r["record"].get("models"),
             "code": r["record"].get("code")} for r in usable(rows)]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(keep, f, ensure_ascii=False, indent=1)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
