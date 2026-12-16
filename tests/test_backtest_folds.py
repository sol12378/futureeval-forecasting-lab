import unittest

from backtest import arms, folds


def row(i, title, resolved, source="polymarket", series="", kind="fb"):
    return {"id": f"{kind}:{i}", "source": source, "title": title, "series": series, "resolved": resolved,
            "asked": "2026-01-01", "price": 0.4, "y": 1, "text": title, "research": ""}


class FoldTests(unittest.TestCase):
    def setUp(self):
        words = [a + b for a in "bcdfghklmn" for b in ("ado", "ilu", "ora", "est", "unt", "ivo", "epa", "omi")]
        self.rows = folds.assign(
            [row(i, f"{w} {w[::-1]} {w}x", "2026-07-15") for i, w in enumerate(words)]
            + [row(100 + i, f"{w}q {w}z {w}v", "2026-11-15") for i, w in enumerate(words)]
            + [row(200, "Will alpha beta gamma win", "2026-05-01"), row(201, "Will alpha beta gamma win again", "2026-11-20")]
            + [row(300, "final score", "2026-08-01", "prophet_arena:Sports")])

    def test_groups_never_straddle_and_sealed_relatives_are_purged(self):
        by_id = {r["id"]: r for r in self.rows}
        self.assertEqual(by_id["fb:200"]["group"], by_id["fb:201"]["group"])
        self.assertEqual(by_id["fb:200"]["split"], "purged")
        self.assertIn(by_id["fb:201"]["split"], folds.BLOCKS)
        self.assertNotIn("fb:300", by_id)

    def test_views_hold_out_whole_groups_and_never_use_sealed_rows(self):
        for parts in folds.views(self.rows).values():
            for learn, held in parts:
                self.assertFalse({self.rows[i]["group"] for i in learn} & {self.rows[i]["group"] for i in held})
                self.assertTrue({self.rows[i]["split"] for i in learn + held} <= {"pre", "cv"})

    def test_time_view_learns_only_from_the_past(self):
        for learn, held in folds.views(self.rows)["time"]:
            if held and learn:
                self.assertLess(max(self.rows[i]["resolved"] for i in learn), min(self.rows[i]["resolved"] for i in held))

    def test_market_price_is_shown_only_to_the_market_arm(self):
        for arm in arms.STEPS:
            self.assertEqual("40%" in arms.prompt(self.rows[0], arm), arm == "market")
        self.assertEqual(arms.parse("x\nProbability: 12.5%"), 0.125)
