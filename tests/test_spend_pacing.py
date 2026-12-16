import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import spend_pacing as sp

NOW = datetime(2026, 11, 30, 3, 0, tzinfo=timezone.utc)


def write(ledger: Path, finished: datetime, claude_by_slot: dict, gpt=0.0, submitted=0, passes=None, mode="tournament"):
    month_dir = ledger / "runs" / finished.strftime("%Y-%m")
    month_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "schema": 1, "mode": mode, "finished_at": finished.isoformat(),
        "cost_usd": {"anthropic": sum(claude_by_slot.values()), "openai": gpt},
        "cost_by_key_slot": {"anthropic": claude_by_slot},
        "questions": [{"key": f"{i}:{i}", "status": "submitted"} for i in range(submitted)],
    }
    if passes is not None:
        record["pace"] = {"passes": passes, "paced": True}
    name = f"{finished.strftime('%Y%m%dT%H%M%SZ')}_{mode}_{len(list(month_dir.iterdir()))}-1.json"
    (month_dir / name).write_text(json.dumps(record))


class ConfigTests(unittest.TestCase):
    def test_parse(self):
        cfg = sp.pace_config({"CLAUDE_SPEND_PACE": "slot=2; usd=168; from=2026-11-30T02:30Z; until=2026-12-04T15:00Z"})
        self.assertEqual(cfg.slot, 2)
        self.assertEqual(cfg.balance_usd, 168.0)
        self.assertEqual(cfg.deadline, datetime(2026, 12, 4, 15, tzinfo=timezone.utc))
        self.assertEqual(cfg.per_day, sp.DEFAULT_PER_DAY)
        self.assertIsNone(sp.pace_config({}))

    def test_monthly(self):
        cfg = sp.pace_config({"CLAUDE_SPEND_PACE": "slot=1;usd=200;monthly=true"})
        self.assertTrue(cfg.monthly)
        self.assertIsNone(cfg.per_day)
        dec = cfg.for_time(datetime(2026, 12, 9, 2, tzinfo=timezone.utc))
        self.assertEqual(dec.start, datetime(2026, 12, 1, tzinfo=timezone.utc))
        self.assertEqual(dec.deadline, datetime(2026, 12, 31, 15, tzinfo=timezone.utc))  # 00:00 JST Jan 1
        feb = cfg.for_time(datetime(2027, 2, 3, tzinfo=timezone.utc))
        self.assertEqual(feb.deadline, datetime(2027, 2, 28, 15, tzinfo=timezone.utc))
        for raw in ("slot=1;usd=200;monthly=yes", "slot=1;usd=200;monthly=true;until=2026-12-04T15:00Z"):
            with self.assertRaises(ValueError, msg=raw):
                sp.pace_config({"CLAUDE_SPEND_PACE": raw})

    def test_rejects_bad_values(self):
        for raw in ("slot=3;usd=1;from=2026-11-30T00:00Z;until=2026-12-01T00:00Z",
                    "slot=2;usd=-1;from=2026-11-30T00:00Z;until=2026-12-01T00:00Z",
                    "slot=2;usd=10;from=2026-12-01T00:00Z;until=2026-11-30T00:00Z",
                    "slot=2;usd=10;from=2026-11-30T00:00;until=2026-12-01T00:00Z",  # no timezone
                    "slot=2;usd=10;until=2026-12-01T00:00Z",
                    "slot=2;usd=10;from=2026-11-30T00:00Z;until=2026-12-01T00:00Z;bogus=1"):
            with self.assertRaises(ValueError, msg=raw):
                sp.pace_config({"CLAUDE_SPEND_PACE": raw})

    def test_fixed_passes(self):
        self.assertEqual(sp.fixed_passes({}), 0)
        self.assertEqual(sp.fixed_passes({"CLAUDE_EXTRA_PASSES": "3"}), 3)
        for bad in ("9", "-1", "x"):
            with self.assertRaises(ValueError):
                sp.fixed_passes({"CLAUDE_EXTRA_PASSES": bad})


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ledger = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_spent_since_counts_only_that_slot_after_start_across_months(self):
        start = datetime(2026, 11, 30, 2, 30, tzinfo=timezone.utc)
        write(self.ledger, start - timedelta(minutes=5), {"2": 50.0})  # before start
        write(self.ledger, start + timedelta(hours=1), {"2": 3.0, "1": 9.0})
        write(self.ledger, datetime(2026, 12, 1, 5, tzinfo=timezone.utc), {"2": 4.5})
        later = datetime(2026, 12, 2, tzinfo=timezone.utc)
        self.assertAlmostEqual(sp.spent_on_slot_since(self.ledger, "anthropic", 2, start, later), 7.5)
        self.assertAlmostEqual(sp.spent_on_slot_since(self.ledger, "anthropic", 1, start, later), 9.0)

    def test_expiring_spend_is_left_out_of_the_monthly_guard(self):
        from budget_guard import BudgetGuard

        cfg = sp.PaceConfig(2, 20.0, datetime(2026, 11, 30, tzinfo=timezone.utc),
                            datetime(2026, 12, 4, 15, tzinfo=timezone.utc))
        write(self.ledger, datetime(2026, 11, 29, tzinfo=timezone.utc), {"2": 30.0})  # before the window
        write(self.ledger, datetime(2026, 11, 30, 5, tzinfo=timezone.utc), {"2": 8.0})
        write(self.ledger, datetime(2026, 12, 1, 5, tzinfo=timezone.utc), {"2": 7.0, "1": 1.0})
        write(self.ledger, datetime(2026, 12, 3, 5, tzinfo=timezone.utc), {"2": 9.0})  # 4 over the $20 grant
        write(self.ledger, datetime(2026, 12, 6, tzinfo=timezone.utc), {"2": 5.0})  # after expiry
        dec = datetime(2026, 12, 7, tzinfo=timezone.utc)
        self.assertAlmostEqual(sp.expiring_spend_this_month(self.ledger, cfg, "anthropic", dec), 12.0)
        nov = datetime(2026, 11, 30, 12, tzinfo=timezone.utc)
        self.assertAlmostEqual(sp.expiring_spend_this_month(self.ledger, cfg, "anthropic", nov), 8.0)

        guard = BudgetGuard.from_env("tournament", {"LEDGER_DIR": str(self.ledger)}, now=dec)
        self.assertAlmostEqual(guard.exclude_slot_spend("anthropic", 2, 12.0), 12.0)
        self.assertAlmostEqual(guard.slot_spend("anthropic", 2), 9.0)  # 21 - 12
        self.assertAlmostEqual(guard.slot_spend("anthropic", 1), 1.0)
        self.assertAlmostEqual(guard.total_spend("anthropic"), 10.0)
        self.assertAlmostEqual(guard.exclude_slot_spend("anthropic", 2, 99.0), 9.0)  # never below zero

    def test_observed_per_day(self):
        write(self.ledger, NOW - timedelta(days=2), {"1": 1.0}, submitted=60)
        write(self.ledger, NOW - timedelta(days=20), {"1": 1.0}, submitted=50)  # outside 14 days
        write(self.ledger, NOW - timedelta(days=1), {"1": 1.0}, submitted=10, mode="test_questions")
        self.assertAlmostEqual(sp.observed_per_day(self.ledger, NOW), 60 / 14)
        self.assertEqual(sp.observed_per_day(Path(self.tmp.name) / "empty", NOW), sp.MIN_PER_DAY)

    def test_monthly_pace_leaves_nothing_out_of_the_guard(self):
        cfg = sp.pace_config({"CLAUDE_SPEND_PACE": "slot=1;usd=200;monthly=true"})
        write(self.ledger, NOW - timedelta(hours=1), {"1": 12.0})
        self.assertEqual(sp.expiring_spend_this_month(self.ledger, cfg, "anthropic", NOW), 0.0)

    def test_estimate_costs_from_recent_runs(self):
        write(self.ledger, NOW - timedelta(days=1), {"2": 9.0}, gpt=2.0, submitted=10)  # base $0.90
        write(self.ledger, NOW - timedelta(hours=5), {"2": 6.3}, gpt=1.0, submitted=3, passes=2)  # 2.10/q
        write(self.ledger, NOW - timedelta(days=30), {"2": 99.0}, submitted=1)  # too old
        write(self.ledger, NOW - timedelta(hours=2), {"2": 5.0})  # idle/failed: no submissions
        costs = sp.estimate_costs(self.ledger, NOW)
        self.assertAlmostEqual(costs.base, 0.90)
        self.assertAlmostEqual(costs.per_pass, 0.60)
        self.assertAlmostEqual(costs.gpt, 3.0 / 13)

    def test_defaults_without_history(self):
        self.assertEqual(sp.estimate_costs(self.ledger, NOW), sp.CostModel())


class DecideTests(unittest.TestCase):
    cfg = sp.PaceConfig(2, 168.0, NOW - timedelta(hours=1), NOW + timedelta(days=4), per_day=5.0)
    costs = sp.CostModel(base=0.9, per_pass=0.75, gpt=0.45)

    def test_few_questions_get_max_passes(self):
        d = sp.decide(self.cfg, 0.0, 2, NOW, self.costs)
        self.assertTrue(d.active)
        self.assertAlmostEqual(d.expected_questions, 22.0)
        self.assertEqual(d.passes, sp.MAX_EXTRA_PASSES)  # $7.6/question wanted

    def test_burst_lowers_passes(self):
        d = sp.decide(self.cfg, 20.0, 60, NOW, self.costs)  # $148 over 80 questions -> $1.85
        self.assertEqual(d.passes, 1)

    def test_never_plans_past_remaining(self):
        cfg = sp.PaceConfig(2, 10.0, NOW - timedelta(days=4), NOW + timedelta(minutes=30), per_day=0)
        d = sp.decide(cfg, 0.0, 4, NOW, self.costs)  # $2.5 each wanted, but 4 x cost must fit $10
        self.assertLessEqual(4 * self.costs.claude(d.passes), 10.0)
        self.assertEqual(d.passes, 2)

    def test_inactive_after_deadline_or_when_spent(self):
        self.assertFalse(sp.decide(self.cfg, 0.0, 3, self.cfg.deadline, self.costs).active)
        self.assertFalse(sp.decide(self.cfg, 170.0, 3, NOW, self.costs).active)
        self.assertEqual(sp.decide(self.cfg, 170.0, 3, NOW, self.costs).passes, 0)

    def test_measured_rate_is_used_when_per_day_unset(self):
        cfg = sp.PaceConfig(1, 100.0, NOW - timedelta(days=1), NOW + timedelta(days=10), per_day=None)
        slow = sp.decide(cfg, 0.0, 1, NOW, self.costs, per_day=2.0)  # 21 questions -> $4.76
        busy = sp.decide(cfg, 0.0, 1, NOW, self.costs, per_day=10.0)  # 101 questions -> $0.99
        self.assertGreater(slow.passes, busy.passes)
        self.assertEqual(busy.passes, 0)

    def test_max_questions_per_run(self):
        self.assertEqual(sp.max_questions_per_run(30.0, self.costs, 0), 17)  # 24 / 1.35
        self.assertEqual(sp.max_questions_per_run(30.0, self.costs, 6), 4)  # 24 / 5.85
        self.assertEqual(sp.max_questions_per_run(30.0, self.costs, 8), 3)  # 24 / 7.35
        self.assertEqual(sp.max_questions_per_run(1.0, self.costs, 6), 1)


class TwoKeyPacingTests(unittest.TestCase):
    def test_both_keys_share_one_monthly_total(self):
        cfg = sp.pace_config({"CLAUDE_SPEND_PACE": "slot=1,2;usd=377;monthly=true"})
        self.assertEqual(cfg.slots, (1, 2))
        self.assertEqual(cfg.for_time(datetime(2026, 12, 16, tzinfo=timezone.utc)).slots, (1, 2))

    def test_bad_slot_lists_are_rejected(self):
        for raw in ("slot=1,1;usd=5;monthly=true", "slot=1,3;usd=5;monthly=true",
                    "slot=1,2;usd=5;from=2026-12-01T00:00Z;until=2026-12-02T00:00Z"):
            with self.assertRaises(ValueError):
                sp.pace_config({"CLAUDE_SPEND_PACE": raw})


if __name__ == "__main__":
    unittest.main()
