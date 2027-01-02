"""AskNews articles as they stood when old questions were forecast, for a fair with / without comparison.

Writes an encrypted file only: artifacts of this public repository can be downloaded by anyone, and the articles are licensed.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone

import research_sources
from budget_guard import BudgetGuard


def parse(raw: str) -> list[tuple[int, datetime]]:
    """"46626@1766000000,..." -> post id and the moment the bot forecast it."""
    pairs = [part.split("@") for part in raw.replace(" ", "").split(",") if part]
    return [(int(post), datetime.fromtimestamp(int(at), timezone.utc)) for post, at in pairs]


def title(post_id: int) -> str:
    import requests
    from metaculus_bot_review.client import ReviewClient

    client = ReviewClient()
    client._sleep_between_requests()
    response = requests.get(f"{client.base_url}/posts/{post_id}/", timeout=client.timeout, **client._get_auth_headers())
    response.raise_for_status()
    return response.json()["question"]["title"]


async def collect(items, guard: BudgetGuard, title=title, search=research_sources.asknews, pause: float = 3.0) -> list[dict]:
    rows = []
    for post_id, until in items:
        if not guard.try_reserve_asknews(research_sources.ASKNEWS_CREDITS):
            print("AskNews credits for this month are used up")
            break
        try:
            rows.append({"post_id": post_id, "until": until.isoformat(), "news": await search(title(post_id), until)})
        except Exception as exc:  # noqa: BLE001 - one failed search must not lose the others
            rows.append({"post_id": post_id, "until": until.isoformat(), "error": str(exc) if isinstance(exc, research_sources.SourceError) else type(exc).__name__,
                         "detail": getattr(exc, "detail", "")})
            if isinstance(exc, research_sources.AskNewsError):
                guard.release_asknews(research_sources.ASKNEWS_CREDITS)
            if len(rows) >= 3 and all("error" in r for r in rows[-3:]):
                print("three failures in a row: stopped")
                break
        await asyncio.sleep(pause)  # Pro plan: one request every two seconds
    return rows


def encrypt(data: bytes, certificate: bytes, out: str) -> None:
    with tempfile.NamedTemporaryFile(suffix=".pem") as cert:
        cert.write(certificate)
        cert.flush()
        subprocess.run(["openssl", "smime", "-encrypt", "-aes256", "-binary", "-outform", "DER", "-out", out, cert.name],
                       input=data, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", required=True)
    parser.add_argument("--cert", required=True, help="base64 of a PEM certificate; only its owner can read the result")
    parser.add_argument("--out", default="news.bin")
    args = parser.parse_args()
    budget = BudgetGuard.from_env("backtest", os.environ)
    found: list[dict] = []
    try:
        found = asyncio.run(collect(parse(args.items), budget))
    finally:
        budget.write_record()
    encrypt(json.dumps(found, ensure_ascii=False).encode(), base64.b64decode(args.cert), args.out)
    print(f"{len(found)} searches, {sum('error' in r for r in found)} failed, {sum(not r.get('news') for r in found)} without articles; "
          f"errors: {sorted({r['error'] for r in found if 'error' in r})}")
