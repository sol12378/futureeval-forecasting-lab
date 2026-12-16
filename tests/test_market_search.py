import asyncio
import json
import unittest
from datetime import datetime, timezone

import httpx

import market_search as ms

SERIES = [{"ticker": "KXFOMCDISSENTCOUNT", "title": "FOMC dissent count"}, {"ticker": "KXNFLGAME", "title": "Professional Football Game"},
          {"ticker": "KXSONG", "title": "Songs at the halftime show"}]


def kalshi_market(event, sub, bid, ask, due):
    return {"event_ticker": event, "ticker": f"{event}-{sub}", "title": "How many dissents?", "yes_sub_title": sub, "open_time": "2026-11-01T00:00:00Z",
            "yes_bid_dollars": bid, "yes_ask_dollars": ask, "volume_fp": "100", "expected_expiration_time": due, "rules_primary": "If N dissent."}


class Site:
    """Fake market sites; records what was asked."""

    def __init__(self, poly_status=200):
        self.poly_status, self.asked = poly_status, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(str(request.url))
        if "polymarket" in request.url.host:
            return httpx.Response(self.poly_status, json={"events": [
                {"id": "1", "title": "What songs will be played?", "endDate": "2027-02-15", "markets": [
                    {"question": "Song X?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.8","0.2"]'}]},
                {"id": "2", "title": "How many dissent?", "endDate": "2026-12-10", "markets": [
                    {"question": "No one?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.62","0.38"]', "volume": "9000"},
                    {"question": "old", "closed": True, "outcomes": '["Yes","No"]', "outcomePrices": '["1","0"]'},
                    {"question": "broken", "outcomes": "nope", "outcomePrices": "[]"}]}]})
        if request.url.path.endswith("/series"):
            return httpx.Response(200, json={"series": SERIES})
        if request.url.path.endswith("/markets"):
            return httpx.Response(200, json={"markets": [
                kalshi_market("DEC", "0", "0.58", "0.60", "2026-12-09T20:00:00Z"), kalshi_market("DEC", "1", "0.20", "0.24", "2026-12-09T20:00:00Z"),
                kalshi_market("MAR", "0", "0.10", "0.12", "2027-03-17T20:00:00Z")]})
        return httpx.Response(200, json=[{"id": "m", "question": "Dissent?", "probability": 0.42}])


def llm(picks, searches=("Fed dissent", "FOMC dissent count")):
    seen = []

    async def invoke(prompt: str) -> str:
        seen.append(prompt)
        return json.dumps({"ids": picks}) if "Candidate prediction markets" in prompt else "```json\n" + json.dumps({"searches": list(searches)}) + "\n```"
    invoke.seen = seen
    return invoke


def find(site, model):
    ms._series_cache.clear()
    return asyncio.run(ms.find("How many FOMC members will dissent in December 2026?", "", datetime(2026, 12, 9, tzinfo=timezone.utc), model,
                               transport=httpx.MockTransport(site)))


class MarketSearchTests(unittest.TestCase):
    def tearDown(self):
        ms._series_cache.clear()

    def test_only_picked_markets_are_shown_with_all_thresholds_of_the_right_event(self):
        model = llm(["K1", "P2"])
        text = find(Site(), model)
        self.assertIn("[0] -> Yes 59.0%", text)
        self.assertIn("[1] -> Yes 22.0%", text)
        self.assertNotIn("2027-03-17", text)
        self.assertIn("Yes 62.0%", text)
        self.assertNotIn("Song", text)
        self.assertNotIn('"old"', text)
        self.assertIn("FOMC dissent count", model.seen[1])

    def test_searches_are_short_not_the_whole_question(self):
        site = Site()
        find(site, llm([]))
        self.assertFalse(any("members" in url for url in site.asked))

    def test_no_match_or_bad_answer_gives_no_evidence(self):
        self.assertEqual(find(Site(), llm([])), "")
        self.assertEqual(find(Site(), llm(["Z9"])), "")

        async def rubbish(_):
            return "sorry"
        self.assertEqual(find(Site(), rubbish), "")

    def test_one_broken_site_does_not_hide_the_others(self):
        self.assertIn("42%", find(Site(poly_status=500), llm(["M1"])))

    def test_series_ranking_prefers_shared_rare_words(self):
        self.assertEqual(ms.rank_series(SERIES, ["FOMC dissent"])[0]["ticker"], "KXFOMCDISSENTCOUNT")
        self.assertEqual(ms.rank_series(SERIES, ["unrelated"]), [])
