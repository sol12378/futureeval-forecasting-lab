"""Tune the mechanism around the LLMs, and check that cross-validation can be trusted.

Shared by every LLM: which procedures to run, how to combine them, whether and how to use a market price.
Refitted for each LLM with the same recipe: calibration (slope and shift on the log-odds).

Gains are points per question on the tournament's scale (100 x ln), against the way the bot works today.
"""
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict, dataclass

import numpy as np

from backtest import folds

LOW, HIGH = 0.01, 0.99


def logit(p):
    p = np.clip(p, LOW, HIGH)
    return np.log(p / (1 - p))


def expit(z):
    return np.clip(1 / (1 + np.exp(-z)), LOW, HIGH)


def points(p, y):
    p = np.clip(p, LOW, HIGH)
    return 100 * np.where(y == 1, np.log(p), np.log(1 - p))


@dataclass(frozen=True)
class Config:
    arms: tuple[str, ...]
    combine: str = "median"  # median | mean | logit
    calibrate: str = "none"  # none | slope | both
    market: str = "none"  # none | half | learned

    def label(self) -> str:
        return f"{'+'.join(self.arms)} | {self.combine} | calib {self.calibrate} | market {self.market}"


BASELINE = Config(("live", "live2"))


def bank(with_market: bool) -> list[Config]:
    sets = [("live",), ("live", "live2"), ("base_rate",), ("belief",), ("opposite",), ("plain",),
            ("live", "base_rate"), ("live", "belief"), ("base_rate", "belief"), ("live", "base_rate", "belief", "opposite"),
            ("live", "live2", "base_rate", "belief", "opposite", "plain")]
    markets = ["none"]
    if with_market:
        sets += [("market",), ("live", "market")]
        markets += ["half", "learned"]
    return [Config(a, c, k, m) for a, c, k, m in
            itertools.product(sets, ("median", "mean", "logit"), ("none", "slope", "both"), markets)]


class Data:
    """Arrays per question; forecasts[llm][arm] may hold NaN where a model gave no answer."""

    def __init__(self, rows: list[dict], answers: dict, llms: list[str]) -> None:
        self.rows, self.llms = rows, llms
        self.y = np.array([r["y"] for r in rows])
        self.price = logit(np.array([r["price"] for r in rows]))
        self.groups = np.array([r["group"] for r in rows])
        self.pre = np.array([r["split"] == "pre" for r in rows])
        self.z: dict[tuple[str, str], np.ndarray] = {}
        self.usable: dict[str, np.ndarray] = {}
        arms = sorted({k.split(":")[1] for a in answers.values() for k in a} - {"recall"})
        for llm in llms:
            for arm in arms:
                values = [answers.get(r["id"], {}).get(f"{llm}:{arm}") for r in rows]
                self.z[llm, arm] = logit(np.array([np.nan if v is None else v for v in values], dtype=float))
            # Before the cutoff a model may learn only from questions it says it does not remember.
            recall = np.array([answers.get(r["id"], {}).get(f"{llm}:recall") == "UNKNOWN" for r in rows])
            self.usable[llm] = ~self.pre | recall
        self._raw: dict = {}

    def raw(self, config: Config, llm: str) -> np.ndarray:
        """One LLM's answers across the procedures, combined, as log-odds."""
        key = (config.arms, config.combine, llm)
        if key not in self._raw:
            self._raw[key] = combine(np.array([self.z[llm, a] for a in config.arms]), config.combine)
        return self._raw[key]


def combine(z: np.ndarray, how: str) -> np.ndarray:
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a question no model answered stays NaN
            if how == "median":
                return np.nanmedian(z, axis=0)
            return np.nanmean(z, axis=0) if how == "logit" else logit(np.nanmean(expit(z), axis=0))


def fit_calibration(z: np.ndarray, y: np.ndarray, both: bool, strength: float = 10.0) -> tuple[float, float]:
    """Shift and slope, pulled towards (0, 1) = leave the model alone."""
    ok = ~np.isnan(z)
    z, y = z[ok], y[ok]
    if len(z) < 30:
        return 0.0, 1.0
    x = np.c_[np.ones(len(z)), z]
    w, prior = np.array([0.0, 1.0]), np.array([0.0, 1.0])
    ridge = np.diag([strength if both else 1e9, strength])
    for _ in range(25):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        step = np.linalg.solve(x.T @ (x * (p * (1 - p))[:, None]) + ridge, x.T @ (p - y) + ridge @ (w - prior))
        w = w - step
        if np.abs(step).max() < 1e-6:
            break
    return float(w[0]), float(w[1])


def fit(data: Data, config: Config, learn: np.ndarray) -> dict:
    params: dict = {"calibration": {}, "market_weight": {"none": 0.0, "half": 0.5}.get(config.market, 0.0)}
    for llm in data.llms:
        use = learn[data.usable[llm][learn]]
        params["calibration"][llm] = ((0.0, 1.0) if config.calibrate == "none" else
                                      fit_calibration(data.raw(config, llm)[use], data.y[use], config.calibrate == "both"))
    if config.market == "learned":
        use = learn[np.all([data.usable[m][learn] for m in data.llms], axis=0)]
        z = ensemble(data, config, params, use)
        ok = ~np.isnan(z)
        grid = np.linspace(0, 1, 21)
        params["market_weight"] = float(max(grid, key=lambda w: points(
            expit((1 - w) * z[ok] + w * data.price[use][ok]), data.y[use][ok]).sum() - 100 * (w - 0.5) ** 2))
    return params


def ensemble(data: Data, config: Config, params: dict, rows: np.ndarray) -> np.ndarray:
    parts = []
    for llm in data.llms:
        shift, slope = params["calibration"][llm]
        if config.combine == "median":  # every single answer votes, as in the live bot
            parts += [shift + slope * data.z[llm, a][rows] for a in config.arms]
        else:
            parts.append(shift + slope * data.raw(config, llm)[rows])
    return combine(np.array(parts), config.combine)


def predict(data: Data, config: Config, params: dict, rows: np.ndarray) -> np.ndarray:
    w = params["market_weight"]
    return expit((1 - w) * ensemble(data, config, params, rows) + w * data.price[rows])


def gains(data: Data, config: Config, parts, base: Config = BASELINE) -> dict[int, float]:
    """Out-of-fold gain over the baseline for every held-out question."""
    out: dict[int, float] = {}
    for learn, held in parts:
        learn, held = np.array(learn, dtype=int), np.array(held, dtype=int)
        if not len(held):
            continue
        new = points(predict(data, config, fit(data, config, learn), held), data.y[held])
        old = points(predict(data, base, fit(data, base, learn), held), data.y[held])
        out.update({int(i): float(g) for i, g in zip(held, new - old) if not np.isnan(g)})
    return out


def summary(data: Data, gain: dict[int, float], seed: int = 0, rounds: int = 2000) -> dict:
    """Mean with an interval that resamples whole groups, because related questions move together."""
    ids = np.array(sorted(gain))
    g = np.array([gain[i] for i in ids])
    _, code = np.unique(data.groups[ids], return_inverse=True)
    total, count = np.bincount(code, g), np.bincount(code)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(total), (rounds, len(total)))
    means = total[pick].sum(1) / count[pick].sum(1)
    return {"n": len(g), "gain": round(float(g.mean()), 2), "se": round(float(means.std()), 2),
            "low": round(float(np.quantile(means, 0.05)), 2), "high": round(float(np.quantile(means, 0.95)), 2)}


def robust_score(data: Data, config: Config, views: dict) -> dict:
    """The selection score: the weakest of the three views, one standard error down."""
    per_view = {name: summary(data, gains(data, config, parts), rounds=400) for name, parts in views.items()}
    return {"score": min(v["gain"] - v["se"] for v in per_view.values()), "views": per_view}


def trust(data: Data, configs: list[Config], repeats: int = 40, seed: int = 1) -> dict:
    """Choose on one half of the groups, look at the other half: does the choice hold up?"""
    cv = np.array([i for i, r in enumerate(data.rows) if r["split"] == "cv"])
    pre = np.flatnonzero(data.pre)
    names = np.unique(data.groups[cv])
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(repeats):
        half = set(rng.choice(names, len(names) // 2, replace=False))
        a = cv[[g in half for g in data.groups[cv]]]
        b = cv[[g not in half for g in data.groups[cv]]]
        hidden = set(data.groups[b])
        early = pre[[g not in hidden for g in data.groups[pre]]]
        fold = {g: k % 4 for k, g in enumerate(rng.permutation(sorted(half)))}
        where = np.array([fold[g] for g in data.groups[a]])
        early_fold = np.array([fold.get(g, -1) for g in data.groups[early]])
        inner = [(np.r_[early[early_fold != k], a[where != k]], a[where == k]) for k in range(4)]
        outer = [(np.r_[early, a], b)]
        rows.append([(np.mean(list(gains(data, c, inner).values())), np.mean(list(gains(data, c, outer).values()))) for c in configs])
    seen = np.array(rows)  # repeat x config x (cv, unseen)
    ranks = lambda v: np.argsort(np.argsort(v))  # noqa: E731
    best = seen[:, :, 0].argmax(1)
    picked = seen[np.arange(repeats), best]
    average = seen.mean(0)
    return {
        "configs": len(configs), "repeats": repeats,
        "rank_correlation_of_averages": round(float(np.corrcoef(ranks(average[:, 0]), ranks(average[:, 1]))[0, 1]), 2),
        "rank_correlation_per_repeat": round(float(np.mean([np.corrcoef(ranks(r[:, 0]), ranks(r[:, 1]))[0, 1] for r in seen])), 2),
        "picked_gain_in_cv": round(float(picked[:, 0].mean()), 2), "picked_gain_unseen": round(float(picked[:, 1].mean()), 2),
        "picked_beats_baseline_unseen": round(float((picked[:, 1] > 0).mean()), 2),
        "best_possible_unseen": round(float(seen[:, :, 1].max(1).mean()), 2),
    }


def load(answer_files: list[str], folder: str, splits: set[str]) -> tuple[list[dict], dict]:
    from backtest import public_data

    answers: dict[str, dict] = {}
    for path in answer_files:
        with open(path, encoding="utf-8") as f:
            content = json.load(f)
        items = content.items() if isinstance(content, dict) else ((r["id"], r) for r in content)
        for key, value in items:
            answers.setdefault(key, {}).update({k: v for k, v in value.items() if ":" in k and not k.endswith(":forecast")})
    rows = folds.assign(public_data.forecastbench(folder) + public_data.prophet_arena(folder))
    asked = {k for k, v in answers.items() if any(not name.endswith(":recall") for name in v)}
    return [r for r in rows if r["split"] in splits and r["id"] in asked], answers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("answers", nargs="+")
    parser.add_argument("--folder", required=True, help="where the public datasets are cached")
    parser.add_argument("--llms", required=True)
    parser.add_argument("--learn-from-old", action="store_true",
                        help="also learn from questions settled before the cutoff (measured: makes models look too reliable)")
    parser.add_argument("--market", action="store_true", help="also allow methods that see the market price")
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    rows, answers = load(args.answers, args.folder, {"pre", "cv"} if args.learn_from_old else {"cv"})
    data = Data(rows, answers, args.llms.split(","))
    print(f"{len(rows)} questions ({int(data.pre.sum())} before the cutoff), usable before the cutoff: "
          + ", ".join(f"{m} {int((data.usable[m] & data.pre).sum())}" for m in data.llms))
    configs, views = bank(args.market), folds.views(rows)
    print("trust check:", json.dumps(trust(data, configs, args.repeats)))
    scored = sorted(((robust_score(data, c, views), c) for c in configs), key=lambda x: -x[0]["score"])
    for result, config in scored[: args.top]:
        print(f"{result['score']:+6.2f}  {config.label()}  "
              + "  ".join(f"{k} {v['gain']:+.1f}±{v['se']:.1f}" for k, v in result["views"].items()))
    best = scored[0][1]
    everything = np.arange(len(rows))
    chosen = {"config": asdict(best), "llms": data.llms, "params": fit(data, best, everything), "cv": scored[0][0]}
    print("per source:", {folds.family(rows[held[0]]): summary(data, gains(data, best, [(learn, held)]))
                          for learn, held in views["source"]})
    print("refitted on all:", json.dumps(chosen["params"]))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(chosen, f, indent=1)


if __name__ == "__main__":
    main()
