"""Numeric procedures: ask an LLM for percentiles, then compare ways of turning them into a distribution.

Asking and tuning are separate: `ask` is the only part that costs anything, `tune` reuses the answers.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

import series_model as sm
from backtest import series_data

WIDE = (2.5, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 97.5)
SIX = (10, 20, 40, 60, 80, 90)

STEPS = """Before answering you write:
(a) The time left until the outcome to the question is known.
(b) The outcome if nothing changed.
(c) The outcome if the current trend continued.
(d) The expectations of experts and markets.
(e) A brief description of an unexpected scenario that results in a low outcome.
(f) A brief description of an unexpected scenario that results in a high outcome.

You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns."""


def show(v: float) -> str:
    """Six significant digits, never in scientific notation."""
    digits = max(0, 5 - math.floor(math.log10(abs(v)))) if v else 0
    text = f"{v:,.{min(digits, 8)}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def stat_percentiles(q: dict, levels=WIDE) -> dict[float, float]:
    """The statistical forecast as percentiles (a fine grid wide enough for any of them)."""
    values = [v for _, v in q["history"]]
    spread = (max(values[-120:]) - min(values[-120:])) or abs(values[-1]) * 0.1 or 1.0
    x = np.linspace(min(values[-120:]) - spread, max(values[-120:]) + spread, 4001)
    cdf = np.maximum.accumulate(sm.history_cdf(values, q["ahead"], x, q["step"]))
    return {p: float(np.interp(p / 100, cdf, x)) for p in levels}


def prompt(q: dict, arm: str) -> str:
    history = q["history"]
    recent = "\n".join(f"{d}: {show(v)}" for d, v in history[-40:])
    values = [v for _, v in history]
    research = (f"Latest published values:\n{recent}\n\nOver the last {len(values)} observations: lowest {show(min(values))}, highest "
                f"{show(max(values))}, mean {show(sum(values) / len(values))}.")
    if arm == "stats":
        table = ", ".join(f"{p:g}%: {show(v)}" for p, v in stat_percentiles(q).items())
        research += (f"\n\nStatistical forecast for the target date, from how this series moved over the same number of observations in the past "
                     f"(percentile: value): {table}. It knows nothing about news or scheduled events. Start from its width and move or "
                     "stretch it only for a concrete reason.")
    levels = SIX if q["type"] == "discrete" else WIDE  # what the live bot asks for
    low, high = q["scaling"]["range_min"], q["scaling"]["range_max"]
    bounds = (f"The question creator thinks the number is likely not higher than {show(high)}. "
              + (f"The question creator thinks the number is likely not lower than {show(low)}." if q["open_lower_bound"] else f"The outcome can not be lower than {show(low)}."))
    lines = "\n".join(f"Percentile {p:g}: XX" for p in levels)
    return (f"You are a professional forecaster.\n\nQuestion: What will be the {q['name']} on {q['resolves']}?\nUnits: {q['unit']}. Resolves to the value "
            f"later published by the source for that date, {q['ahead']} observation(s) after the latest one below.\n\nYour research assistant says:\n"
            f"{research}\n\nToday is {q['asked']}. Use only what can be known today.\n{bounds}\n\n{STEPS}\n\nNever use scientific notation. The last "
            f"thing you write is your final answer, values rising from the first line to the last:\n{lines}")


def parse(text: str) -> dict[str, float] | None:
    found = {}
    for p, v in re.findall(r"Percentile\s+([\d.]+)\W*?:\W*?(-?[\d][\d,]*\.?\d*)", (text or "").replace("−", "-").replace("$", "")):
        found[f"{float(p):g}"] = float(v.replace(",", ""))
    values = [found[k] for k in sorted(found, key=float)]
    return found if len(found) >= 5 and all(a <= b for a, b in zip(values, values[1:])) else None


async def ask(rows, names, arms, parallel, call, guard, out_path) -> None:
    from backtest.arms import LLMS

    gate, out, errors = asyncio.Semaphore(parallel), {q["id"]: {} for q in rows}, {}

    async def one(q, name, arm):
        provider, model, extra = LLMS[name]
        async with gate:
            try:
                guard.assert_can_spend("numeric procedure test")
                response = await call(provider, model=model, max_tokens=8000,
                                      messages=[{"role": "user", "content": prompt(q, arm.rstrip("2"))}], **extra)
                out[q["id"]][f"{name}:{arm}"] = parse(response.choices[0].message.content)
            except Exception as exc:  # noqa: BLE001 - count and go on
                key = f"{name}:{arm}:{type(exc).__name__}"
                errors[key] = errors.get(key, 0) + 1

    await asyncio.gather(*(one(q, n, a) for q in rows for n in names for a in arms))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print("errors", errors, "| answers without a usable forecast", sum(v is None for a in out.values() for v in a.values()))


# ------------------------------------------------------------------ the mechanism
@dataclass(frozen=True)
class Config:
    """arm: which prompt. shape: how percentiles become a CDF. width and weight: numbers, or "fit" to learn them."""
    arm: str = "live"
    shape: str = "library"  # library (today) | smooth
    width: float | str = 1.0
    weight: float | str = 0.0  # share of the statistical forecast

    def label(self) -> str:
        return f"{self.arm} | {self.shape} | width {self.width} | history weight {self.weight}"


BASELINE = Config()
WIDTHS, WEIGHTS = (0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5), (0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0)


def bank() -> list[Config]:
    return [BASELINE, Config(arm="stats")] + [Config(a, "smooth", w, h) for a, w, h in product(("live", "stats"), (1.0, "fit"), (0.0, 0.3, 0.5, "fit"))]


def library_cdf(q: dict, percentiles: dict[str, float]) -> list[float] | None:
    """Exactly what the live bot submits for these percentiles."""
    from forecasting_tools import NumericQuestion
    from forecasting_tools.data_models.numeric_report import NumericDistribution, Percentile

    question = NumericQuestion(question_text="q", lower_bound=q["scaling"]["range_min"], upper_bound=q["scaling"]["range_max"],
                               open_lower_bound=q["open_lower_bound"], open_upper_bound=q["open_upper_bound"], zero_point=None, cdf_size=q["cdf_size"])
    try:
        made = NumericDistribution.from_question([Percentile(percentile=float(p) / 100, value=v) for p, v in sorted(percentiles.items(), key=lambda t: float(t[0]))], question)
        return [p.percentile for p in made.get_cdf()]
    except Exception:  # noqa: BLE001 - the live bot drops such a forecast too
        return None


class Data:
    def __init__(self, rows: list[dict], answers: dict, llms: list[str]) -> None:
        self.rows, self.llms, self.answers = rows, llms, answers
        self.x = [sm.grid(q["scaling"], q["cdf_size"]) for q in rows]
        self.history = [sm.history_cdf([v for _, v in q["history"]], q["ahead"], x, q["step"]) for q, x in zip(rows, self.x)]
        self._cdf: dict = {}
        self._points: dict = {}

    def one(self, i: int, llm: str, config: Config, width: float) -> np.ndarray | None:
        """CDF from one LLM; its repeated answers (live, live2) are averaged."""
        key = (i, llm, config.arm, config.shape, width)
        if key not in self._cdf:
            q, made = self.rows[i], []
            for name in (config.arm, config.arm + "2"):
                percentiles = self.answers.get(q["id"], {}).get(f"{llm}:{name}")
                if percentiles:
                    cdf = library_cdf(q, percentiles) if config.shape == "library" else sm.smooth_cdf({float(p) / 100: v for p, v in percentiles.items()}, self.x[i], width)
                    if cdf is not None:
                        made.append(np.asarray(cdf))
            self._cdf[key] = np.mean(made, axis=0) if made else None
        return self._cdf[key]

    def points(self, i: int, config: Config, widths: dict[str, float], weight: float) -> float:
        key = (i, config.arm, config.shape, tuple(sorted(widths.items())), weight)
        if key not in self._points:
            q = self.rows[i]
            parts = [c for c in (self.one(i, m, config, widths[m]) for m in self.llms) if c is not None]
            if not parts:
                self._points[key] = math.nan
            else:
                cdf = np.median(parts, axis=0)
                if config.shape != "library":
                    cdf = sm.finish((1 - weight) * cdf + weight * self.history[i], q["open_lower_bound"], q["open_upper_bound"])
                self._points[key] = 50 * math.log(max(mass(q, cdf), 1e-6))
        return self._points[key]


def mass(q: dict, cdf) -> float:
    from backtest.scoring import outcome_probability

    return outcome_probability({"type": q["type"], "resolution": q["resolution"], "scaling": q["scaling"]}, cdf)


def fit(data: Data, config: Config, learn: list[int]) -> tuple[dict[str, float], float]:
    """Width for each LLM by itself, then one history weight; both pulled gently towards "change nothing"."""
    widths = {}
    for m in data.llms:
        widths[m] = float(config.width) if config.width != "fit" else 1.0
        if config.width == "fit" and len(learn) >= 30:
            single = Data.__new__(Data)
            single.__dict__.update(data.__dict__, llms=[m], _points={})
            widths[m] = max(WIDTHS, key=lambda w: np.nansum([single.points(i, config, {m: w}, 0.0) for i in learn]) - 60 * math.log(w) ** 2)
    weight = 0.0 if config.weight == "fit" else float(config.weight)
    if config.weight == "fit" and len(learn) >= 30:
        weight = max(WEIGHTS, key=lambda h: np.nansum([data.points(i, config, widths, h) for i in learn]) - 20 * h ** 2)
    return widths, weight


def gains(data: Data, config: Config, parts, base: Config = BASELINE) -> dict[int, float]:
    out = {}
    for learn, held in parts:
        new, old = fit(data, config, learn), fit(data, base, learn)
        for i in held:
            g = data.points(i, config, *new) - data.points(i, base, *old)
            if not math.isnan(g):
                out[i] = g
    return out


def cluster(q: dict) -> str:
    """Series of one family move together in the same fortnight."""
    return f"{q['family']}:{series_data.date.fromisoformat(q['asked']).toordinal() // 14}"


def summary(data: Data, gain: dict[int, float], rounds: int = 2000) -> dict:
    ids = sorted(gain)
    g = np.array([gain[i] for i in ids])
    _, code = np.unique([cluster(data.rows[i]) for i in ids], return_inverse=True)
    total, count = np.bincount(code, g), np.bincount(code)
    pick = np.random.default_rng(0).integers(0, len(total), (rounds, len(total)))
    means = total[pick].sum(1) / count[pick].sum(1)
    return {"n": len(g), "gain": round(float(g.mean()), 2), "se": round(float(means.std()), 2),
            "low": round(float(np.quantile(means, 0.05)), 2), "high": round(float(np.quantile(means, 0.95)), 2)}


def views(rows: list[dict]) -> dict[str, list[tuple[list[int], list[int]]]]:
    """Hold out whole series, later months, and whole families of series."""
    every = range(len(rows))
    number = {s: k % 5 for k, s in enumerate(sorted({q["series"] for q in rows}, key=lambda s: series_data.hashlib.sha256(s.encode()).hexdigest()))}
    out = {"series": [([i for i in every if number[rows[i]["series"]] != k], [i for i in every if number[rows[i]["series"]] == k]) for k in range(5)]}
    out["time"] = [([i for i in every if rows[i]["resolves"] < start], [i for i in every if start <= rows[i]["asked"] < end])
                   for start, end in (("2026-08-01", "2026-09-01"), ("2026-09-01", "2026-10-01"))]
    out["family"] = [([i for i in every if rows[i]["family"] != f], [i for i in every if rows[i]["family"] == f]) for f in sorted({q["family"] for q in rows})]
    return out


def trust(data: Data, configs: list[Config], repeats: int = 30) -> dict:
    """Choose by cross-validation on half of the series, then look at the other half."""
    names = sorted({q["series"] for q in data.rows})
    rng, seen = np.random.default_rng(1), []
    for _ in range(repeats):
        order = list(rng.permutation(names))
        half, fold = set(order[: len(order) // 2]), {s: k % 4 for k, s in enumerate(order)}
        a = [i for i, q in enumerate(data.rows) if q["series"] in half]
        b = [i for i, q in enumerate(data.rows) if q["series"] not in half]
        inner = [([i for i in a if fold[data.rows[i]["series"]] != k], [i for i in a if fold[data.rows[i]["series"]] == k]) for k in range(4)]
        seen.append([(np.mean(list(gains(data, c, inner).values())), np.mean(list(gains(data, c, [(a, b)]).values()))) for c in configs])
    table = np.array(seen)
    best = table[:, :, 0].argmax(1)
    picked = table[np.arange(repeats), best]
    ranks = lambda v: np.argsort(np.argsort(v))  # noqa: E731
    mean = table.mean(0)
    return {"rank_correlation": round(float(np.corrcoef(ranks(mean[:, 0]), ranks(mean[:, 1]))[0, 1]), 2), "picked_gain_in_cv": round(float(picked[:, 0].mean()), 2),
            "picked_gain_unseen": round(float(picked[:, 1].mean()), 2), "picked_beats_baseline_unseen": round(float((picked[:, 1] > 0).mean()), 2)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llms", required=True)
    parser.add_argument("--arms", default="live,live2,stats,stats2")
    parser.add_argument("--split", default="cv", choices=["cv", "N1", "N2"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--parallel", type=int, default=40)
    parser.add_argument("--folder", default="series_cache")
    parser.add_argument("--out", default="results.json")
    args = parser.parse_args()
    import os

    from agentic import KeyedCaller
    from api_keys import KeyPool
    from budget_guard import BudgetGuard

    os.makedirs(args.folder, exist_ok=True)
    rows, failed = series_data.build(args.folder)
    rows = [q for q in rows if q["split"] == args.split]
    rows = rows[:: max(1, len(rows) // args.limit)][: args.limit] if args.limit else rows
    print(f"{len(rows)} questions ({args.split}), fingerprint {series_data.fingerprint(rows)}, sources failed: {failed}", flush=True)
    guard = BudgetGuard.from_env("backtest")
    pools = {p: KeyPool(p) for p in ("anthropic", "openai")}
    guard.attach_key_pools(pools)
    for pool in pools.values():
        pool.activate()
    guard.install()
    try:
        asyncio.run(ask(rows, args.llms.split(","), args.arms.split(","), args.parallel, KeyedCaller(pools), guard, args.out))
    finally:
        guard.write_record({"notes": [f"numeric n={len(rows)} {args.llms} {args.arms} {args.split}"]})
    print("\n".join(guard.summary_lines()))


if __name__ == "__main__":
    main()
