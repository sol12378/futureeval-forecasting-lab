import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest import mock

import seasons

LIST = [
    {"id": 33121, "slug": "fall-futureeval-2026", "name": "Fall 2026 FutureEval Bot Tournament", "start_date": "2026-09-28T00:00:00Z", "close_date": "2027-01-06T00:00:00Z"},
    {"id": 33200, "slug": "spring-futureeval-2027", "name": "Spring 2027 FutureEval Bot Tournament", "start_date": "2027-01-11T00:00:00Z", "close_date": "2027-05-06T00:00:00Z"},
    {"id": 33022, "slug": "summer-futureeval-2026", "name": "Summer 2026 FutureEval Bot Tournament", "start_date": "2026-05-11T00:00:00Z", "close_date": "2026-09-01T00:00:00Z"},
    {"id": 33108, "slug": "metaculus-cup-fall-2026", "name": "Metaculus Cup Fall 2026", "start_date": "2026-09-01", "close_date": "2027-01-06"},
    {"id": 5, "slug": "minibench", "name": "MiniBench (FutureEval, fall)", "start_date": None, "close_date": None},
    {"id": 6, "slug": "pro-futureeval-fall-2026", "name": "Pro comparison, FutureEval Fall 2026", "start_date": None, "close_date": "2027-01-06"},
]
CLIENT = SimpleNamespace(CURRENT_AI_COMPETITION_ID=33121)


def at(text):
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


class SeasonTests(unittest.TestCase):
    def ids(self, when, projects=LIST):
        with mock.patch.object(seasons, "fetch", return_value=seasons.parse(projects)):
            return seasons.running(CLIENT, at(when))

    def test_only_bot_seasons_are_recognised(self):
        self.assertEqual([s.id for s in seasons.parse(LIST)], [33022, 33121, 33200])

    def test_new_season_joins_when_it_starts(self):
        self.assertEqual(self.ids("2026-12-17")[0], [33121])
        self.assertEqual(self.ids("2027-01-12")[0], [33121, 33200])
        self.assertFalse(self.ids("2027-01-12")[2])

    def test_alarm_only_when_no_successor_appears(self):
        self.assertFalse(self.ids("2027-01-09", LIST[:1])[2])
        self.assertTrue(self.ids("2027-01-20", LIST[:1])[2])

    def test_no_alarm_while_the_next_season_is_announced(self):
        later = [LIST[0], {**LIST[1], "start_date": "2027-01-25T00:00:00Z"}]
        ids, note, alarm = self.ids("2027-01-20", later)
        self.assertFalse(alarm)
        self.assertIn("next: spring-futureeval-2027 from 2027-01-25", note)

    def test_unreadable_list_keeps_the_pinned_season(self):
        with mock.patch.object(seasons, "fetch", side_effect=RuntimeError("token abc")):
            ids, note, alarm = seasons.running(CLIENT)
        self.assertEqual((ids, alarm), ([33121], False))
        self.assertNotIn("abc", note)

    def test_only_this_years_acx_contest_counts(self):
        boards = [{"id": 1, "slug": "ACX2026", "start_date": "2026-01-01", "close_date": "2027-02-01"},
                  {"id": 2, "slug": "ACX2027", "start_date": "2027-01-10", "close_date": "2028-01-01"},
                  {"id": 3, "slug": "acx-questions", "start_date": None, "close_date": None}]
        with mock.patch.object(seasons, "_projects", return_value=boards):
            self.assertEqual(seasons.acx(None, at("2027-01-05"))[0], [])
            self.assertEqual(seasons.acx(None, at("2027-01-11"))[0], [2])
        with mock.patch.object(seasons, "_projects", side_effect=RuntimeError("token abc")):
            ids, note = seasons.acx(None)
        self.assertEqual(ids, [])
        self.assertNotIn("abc", note)


if __name__ == "__main__":
    unittest.main()
