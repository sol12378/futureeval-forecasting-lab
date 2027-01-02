import asyncio
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import httpx

import research_sources
from budget_guard import BudgetGuard


def article(day, name):
    return {"pub_date": f"2027-01-{day:02d}T10:30:00Z", "title": name, "article_url": name, "summary": "a\nb"}


class AskNewsTests(unittest.TestCase):
    def search(self, reply, **kwargs):
        client = httpx.AsyncClient

        async def no_wait(_seconds):
            return None

        with patch.object(research_sources.httpx, "AsyncClient", lambda **_k: client(transport=httpx.MockTransport(reply))), \
                patch.object(research_sources.asyncio, "sleep", no_wait):
            return asyncio.run(research_sources.asknews("Will X happen?", **kwargs))

    def test_latest_and_archive_are_merged_newest_first(self):
        seen = []

        def reply(request):
            seen.append(request.url.params)
            if len(seen) == 1:
                return httpx.Response(429)
            return httpx.Response(200, json={"as_dicts": [article(3, "new")] if len(seen) == 2 else [article(1, "old"), article(3, "new")]})

        self.assertEqual(self.search(reply).splitlines(), ["- [2027-01-03 10:30] new (new): a b", "- [2027-01-01 10:30] old (old): a b"])
        hours = [(int(p["end_timestamp"]) - int(p["start_timestamp"])) / 3600 for p in seen[1:]]
        self.assertEqual(hours, [47, 1080])  # 47 hours stays at 1 credit
        self.assertTrue(all(p["n_articles"] == "10" for p in seen))  # Pro refuses more

    def test_archive_is_skipped_without_credits(self):
        calls = []
        self.search(lambda r: calls.append(1) or httpx.Response(200, json={"as_dicts": []}), reserve=lambda credits: credits == 1)
        self.assertEqual(len(calls), 1)

    def test_refused_search_is_given_back_and_hides_the_detail(self):
        back = []
        with self.assertRaises(research_sources.SourceError) as caught:
            self.search(lambda _r: httpx.Response(400, text="private"), release=back.append)
        self.assertEqual((str(caught.exception), back), ("AskNews HTTP 400", [1, 5]))

    def test_archive_credits_follow_the_month(self):
        with tempfile.TemporaryDirectory() as tmp:
            def guard(day, used=0):
                g = BudgetGuard.from_env("tournament", {"LEDGER_DIR": tmp, "ASKNEWS_MONTHLY_CREDITS": "600"}, datetime(2027, 4, day, tzinfo=timezone.utc))
                g.asknews_credits_before = used
                return g
            self.assertTrue(guard(3, 110).try_reserve_asknews(5))  # 10% + 10% of 600 = 120
            self.assertFalse(guard(3, 118).try_reserve_asknews(5))
            self.assertTrue(guard(3, 118).try_reserve_asknews(1))  # the cheap search goes on
            self.assertTrue(guard(30, 590).try_reserve_asknews(5))
            self.assertFalse(guard(30, 600).try_reserve_asknews(1))


if __name__ == "__main__":
    unittest.main()
