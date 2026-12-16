"""Can the Actions runner reach each public data source the agents use? No keys printed, no LLM calls."""
import asyncio
import time
from datetime import datetime, timezone

from agent_tools import Toolbox

ASOF = datetime(2026, 12, 1, 18, tzinfo=timezone.utc)
CALLS = [
    ("open_page", {"url": "https://www.nasa.gov", "find": ""}),
    ("open_page", {"url": "https://science.nasa.gov/blogs/voyager/", "find": ""}),
    ("price_history", {"symbol": "AAPL", "horizon_days": 10}),
    ("price_history", {"symbol": "RELIANCE.NS", "horizon_days": 10}),
    ("fred_series", {"series_id": "ICSA", "steps_ahead": 1}),
    ("fred_search", {"text": "initial claims"}),
    ("treasury_fiscal_data", {"endpoint": "v1/accounting/mts/mts_table_1", "fields": "record_date,classification_desc",
                              "filter": "", "rows": 2}),
    ("wikipedia", {"title": "Voyager 1", "find": "carrier"}),
    ("earthquakes", {"start": "2026-11-01", "end": "2026-11-30", "min_magnitude": 6}),
]


async def main() -> None:
    for label, box in (("as of 2026-12-01", Toolbox(ASOF)), ("live", Toolbox())):
        for name, args in CALLS:
            start = time.time()
            text = await box.call(name, args)
            print(f"{label} {name} {list(args.values())[0]}: ok={box.calls[-1]['ok']} {len(text)} chars "
                  f"{time.time() - start:.1f}s {text[:60]!r}" if box.calls[-1]["ok"] else
                  f"{label} {name} {list(args.values())[0]}: FAILED {text[:80]} {time.time() - start:.1f}s")


if __name__ == "__main__":
    asyncio.run(main())
