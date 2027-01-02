import asyncio
import json
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import httpx

import research_sources
from backtest import news
from budget_guard import BudgetGuard

NOON = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)


class AskNewsTests(unittest.TestCase):
    def test_only_articles_collected_before_the_cut_off(self):
        seen = []

        def reply(request):
            seen.append(request)
            if len(seen) == 1:
                return httpx.Response(429)
            return httpx.Response(200, json={"as_dicts": [
                {"pub_date": f"2026-11-0{d}T10:30:00Z", "title": f"T{d}", "article_url": "u", "summary": "a\nb"} for d in (3, 9)]})

        text = self.search(reply)
        params = seen[-1].url.params
        self.assertEqual(int(params["end_timestamp"]), int(NOON.timestamp()))
        self.assertEqual(int(params["end_timestamp"]) - int(params["start_timestamp"]), 45 * 86400)
        self.assertEqual(params["time_filter"], "crawl_date")
        self.assertEqual(text.splitlines(), ["- [2026-11-09 10:30] T9 (u): a b", "- [2026-11-03 10:30] T3 (u): a b"])

    def test_refusal_keeps_the_detail_out_of_the_message(self):
        with self.assertRaises(research_sources.AskNewsError) as caught:
            self.search(lambda _r: httpx.Response(400, text="private detail"))
        self.assertEqual((str(caught.exception), caught.exception.detail), ("AskNews HTTP 400", "private detail"))

    def search(self, reply):
        client = httpx.AsyncClient

        async def no_wait(_seconds):
            return None

        with patch.object(research_sources.httpx, "AsyncClient", lambda **_k: client(transport=httpx.MockTransport(reply))), \
                patch.object(research_sources.asyncio, "sleep", no_wait):
            return asyncio.run(research_sources.asknews("Will X happen?", NOON))

    def test_past_search_counts_credits_and_survives_a_failure(self):
        async def search(text, until):
            if text == "2":
                raise TimeoutError
            return f"news for {text} until {until:%Y-%m-%d}"

        with tempfile.TemporaryDirectory() as tmp:
            guard = BudgetGuard.from_env("backtest", {"LEDGER_DIR": tmp, "ASKNEWS_MONTHLY_CREDITS": "12"})
            rows = asyncio.run(news.collect(news.parse("1@1764590400, 2@1764590400,3@1764590400"), guard, title=str, search=search, pause=0))
        self.assertEqual([r.get("news") or r["error"] for r in rows], ["news for 1 until 2025-12-01", "TimeoutError"])
        self.assertEqual(guard.asknews_credits, 10)

    def test_only_the_key_owner_can_read_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            key, cert, out = (Path(tmp) / n for n in ("k.pem", "c.pem", "o.bin"))
            subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", cert, "-subj", "/CN=t", "-days", "2"],
                           check=True, capture_output=True)
            news.encrypt(json.dumps(["secret article"]).encode(), cert.read_bytes(), str(out))
            self.assertNotIn(b"secret article", out.read_bytes())
            plain = subprocess.run(["openssl", "smime", "-decrypt", "-binary", "-inform", "DER", "-in", out, "-inkey", key, "-recip", cert],
                                   check=True, capture_output=True).stdout
        self.assertEqual(json.loads(plain), ["secret article"])


if __name__ == "__main__":
    unittest.main()
