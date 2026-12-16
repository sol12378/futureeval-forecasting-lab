import unittest

import numpy as np

from backtest import tune


def make(n=600, slope=0.5, seed=0, signal=1.0):
    """A world where the model is overconfident: the honest log-odds are `slope` times what it says."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1.5, n)
    y = rng.random(n) < 1 / (1 + np.exp(-slope * z * signal))
    rows = [{"id": f"fb:{i}", "source": "polymarket", "split": "cv", "group": f"g{i // 2}", "price": 0.5, "y": int(y[i]),
             "resolved": f"2026-0{7 + i % 3}-10"} for i in range(n)]
    noisy = lambda: 1 / (1 + np.exp(-(z + rng.normal(0, 0.3, n))))  # noqa: E731
    arms = ("live", "live2", "base_rate", "belief", "opposite", "plain", "market")
    said = {a: noisy() for a in arms}
    answers = {f"fb:{i}": {f"m:{a}": float(said[a][i]) for a in arms} for i in range(n)}
    return tune.Data(rows, answers, ["m"])


class TuneTests(unittest.TestCase):
    def test_calibration_recovers_overconfidence_and_gains_out_of_fold(self):
        data = make()
        config = tune.Config(("live", "live2"), "logit", "slope")
        _, slope = tune.fit(data, config, np.arange(600))["calibration"]["m"]
        self.assertAlmostEqual(slope, 0.5, delta=0.15)
        self.assertGreater(tune.summary(data, tune.gains(data, config, tune.folds.views(data.rows)["group"]))["gain"], 0)

    def test_baseline_gains_nothing_over_itself(self):
        data = make()
        values = tune.gains(data, tune.BASELINE, tune.folds.views(data.rows)["group"])
        self.assertEqual(max(abs(v) for v in values.values()), 0)

    def test_remembered_questions_are_not_learned_from(self):
        data = make()
        data.rows[0]["split"] = "pre"
        answers = {"fb:0": {"m:live": 0.9, "m:recall": "YES"}, "fb:1": {"m:live": 0.9}}
        fresh = tune.Data(data.rows[:2], answers, ["m"])
        self.assertEqual(fresh.usable["m"].tolist(), [False, True])

    def test_trust_check_on_pure_noise_shows_no_unseen_gain(self):
        rng = np.random.default_rng(3)
        data = make(400, slope=1.0)
        data.y = (rng.random(400) < 0.5).astype(int)
        configs = [tune.Config((a,), "logit") for a in ("live", "base_rate", "belief", "opposite", "plain")]
        report = tune.trust(data, configs, repeats=20)
        self.assertGreater(report["picked_gain_in_cv"], report["picked_gain_unseen"])
