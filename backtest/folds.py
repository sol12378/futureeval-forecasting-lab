"""Splits for the public question pool. Everything here is decided before any method is scored.

Related questions (same series, or near-identical titles) form one group and never straddle a split.
- pre    settled before the models' training cutoff: never used to judge, and by default not learned from either: even without the
         questions a model says it remembers, calibration fitted on them made later forecasts worse
- cv     settled after the cutoff: learned from and judged by cross-validation
- T1..T3 sealed blocks, each opened once, for one chosen method
- purged pre/cv questions whose group also has a sealed member
Sports are left out: the target tournament has few, and they would dominate.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict

CUTOFF, SEAL_FROM = "2026-07-01", "2026-10-01"
SEED = "cv-2026-12-16"
BLOCKS = ("T1", "T2", "T3")
STOP = set("the a an of in on by will be is as at to for and or what which how many much between from with its it than "
           "more before after during have has do does did 2024 2025 2026 2027 january february march april may june july "
           "august september october november december".split())


def _h(text: str) -> float:
    return int(hashlib.sha256(f"{SEED}:{text}".encode()).hexdigest()[:12], 16) / 16**12


def tokens(title: str) -> frozenset[str]:
    return frozenset(w for w in re.findall(r"[a-z0-9']+", title.lower()) if w not in STOP and not w.isdigit())


def add_groups(rows: list[dict], threshold: float = 0.6) -> None:
    parent = list(range(len(rows)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_series: dict[str, int] = {}
    toks = [tokens(r["title"]) for r in rows]
    index = defaultdict(list)
    for i, r in enumerate(rows):
        if r["series"]:
            parent[find(i)] = find(by_series.setdefault(r["series"], i))
        seen = defaultdict(int)
        for w in toks[i]:
            for j in index[w]:
                seen[j] += 1
            index[w].append(i)
        for j, shared in seen.items():
            if shared / len(toks[i] | toks[j]) >= threshold:
                parent[find(i)] = find(j)
    names: dict[int, str] = {}
    for i in sorted(range(len(rows)), key=lambda k: rows[k]["id"]):
        names.setdefault(find(i), rows[i]["id"])
    for i, r in enumerate(rows):
        r["group"] = names[find(i)]


def assign(rows: list[dict]) -> list[dict]:
    rows = [r for r in rows if not r["source"].endswith(":Sports")]
    add_groups(rows)
    members = defaultdict(list)
    for r in rows:
        members[r["group"]].append(r)
    for group, rs in members.items():
        latest = max(r["resolved"] for r in rs)
        has_pa = any(r["id"].startswith("pa") and r["resolved"] >= CUTOFF for r in rs)
        sealed = latest >= SEAL_FROM or (has_pa and _h("pa" + group) < 0.5)
        block = BLOCKS[int(_h("block" + group) * 3)]
        for r in rs:
            clean = r["resolved"] >= (CUTOFF if has_pa and latest < SEAL_FROM else SEAL_FROM)
            r["split"] = (block if clean else "purged") if sealed else "cv" if r["resolved"] >= CUTOFF else "pre"
    return rows


def family(row: dict) -> str:
    """Where a question comes from, for leave-one-source-out."""
    if row["id"].startswith("pa"):
        return "pa:" + ("money" if row["source"].split(":")[1] in ("Financials", "Economics", "Crypto", "Companies", "Commodities")
                        else "politics" if row["source"].split(":")[1] in ("Politics", "Elections", "Mentions") else "other")
    return "fb:" + (row["source"] if row["source"] in ("polymarket", "kalshi") else "community")


def views(rows: list[dict]) -> dict[str, list[tuple[list[int], list[int]]]]:
    """Three ways to hold questions out; a method must win in all of them. Indices into rows."""
    cv = [i for i, r in enumerate(rows) if r["split"] == "cv"]
    learn = [i for i, r in enumerate(rows) if r["split"] in ("pre", "cv")]
    out = {"group": [], "time": [], "source": []}
    for k in range(5):
        held = [i for i in cv if int(_h("fold" + rows[i]["group"]) * 5) == k]
        groups = {rows[i]["group"] for i in held}
        out["group"].append(([i for i in learn if rows[i]["group"] not in groups], held))
    for start, end in (("2026-07-01", "2026-08-01"), ("2026-08-01", "2026-09-01"), ("2026-09-01", "2026-10-01")):
        held = [i for i in cv if start <= rows[i]["resolved"] < end]
        groups = {rows[i]["group"] for i in held}
        out["time"].append(([i for i in learn if rows[i]["resolved"] < start and rows[i]["group"] not in groups], held))
    for name in sorted({family(rows[i]) for i in cv}):
        held = [i for i in cv if family(rows[i]) == name]
        groups = {rows[i]["group"] for i in held}
        out["source"].append(([i for i in learn if family(rows[i]) != name and rows[i]["group"] not in groups], held))
    return out
