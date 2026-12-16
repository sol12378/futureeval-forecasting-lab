"""Are the API keys alive, and can any endpoint report their balance?

Neither provider documents a balance endpoint for ordinary API keys, so this sends one tiny
request per key and tries the billing/cost endpoints that exist. It prints only HTTP status,
error type and yes/no facts: never keys, organisation ids or raw error text (public logs).
"""
from __future__ import annotations

import hashlib
import os
from datetime import datetime, timedelta, timezone

import httpx

KEYS = {
    "Claude key 1": ("anthropic", "ANTHROPIC_API_KEY"),  # env var names  # gitleaks:allow
    "Claude key 2": ("anthropic", "ANTHROPIC_API_KEY_2"),  # gitleaks:allow
    "GPT key 1": ("openai", "OPENAI_API_KEY"),
    "GPT key 2": ("openai", "OPENAI_API_KEY_2"),
}
CREDIT_MARKERS = ("credit balance is too low", "spend_limit", "usage limits", "insufficient_quota",
                  "credit_balance_exhausted", "exceeded your current quota", "billing_hard_limit")


def describe(resp: httpx.Response) -> str:
    if resp.status_code < 400:
        return f"HTTP {resp.status_code} OK"
    try:
        err = resp.json().get("error") or {}
        kind = err.get("code") or err.get("type") if isinstance(err, dict) else "error"
    except ValueError:
        kind = "non-JSON"
    out_of_credit = any(m in resp.text.lower() for m in CREDIT_MARKERS)
    return f"HTTP {resp.status_code} {str(kind)[:60]}" + (" [OUT OF CREDIT / LIMIT]" if out_of_credit else "")


def org_fingerprint(resp: httpx.Response) -> str:
    org = resp.headers.get("anthropic-organization-id") or resp.headers.get("openai-organization") or ""
    return hashlib.sha256(org.encode()).hexdigest() if org else ""


def main() -> None:
    now = datetime.now(timezone.utc)
    start = now - timedelta(days=now.day - 1)
    orgs: dict[str, str] = {}
    with httpx.Client(timeout=60) as client:
        for name, (provider, env) in KEYS.items():
            key = os.environ.get(env, "").strip()
            if not key:
                print(f"{name}: not configured")
                continue
            if provider == "anthropic":
                headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
                ping = client.post("https://api.anthropic.com/v1/messages", headers=headers, json={
                    "model": "claude-haiku-5-5", "max_tokens": 16, "messages": [{"role": "user", "content": "Say ok"}]})
                probes = {
                    "cost report (admin only)": ("https://api.anthropic.com/v1/organizations/cost_report",
                                                 {"starting_at": start.strftime("%Y-%m-01T00:00:00Z")}),
                }
            else:
                headers = {"Authorization": f"Bearer {key}"}
                ping = client.post("https://api.openai.com/v1/responses", headers=headers, json={
                    "model": "gpt-6.2-sol", "max_output_tokens": 16, "input": "Say ok"})
                probes = {
                    "costs (admin only)": ("https://api.openai.com/v1/organization/costs",
                                           {"start_time": int(start.timestamp())}),
                    "credit_grants (undocumented)": ("https://api.openai.com/v1/dashboard/billing/credit_grants", {}),
                }
            orgs[name] = org_fingerprint(ping)
            print(f"{name}: minimal request -> {describe(ping)}")
            for label, (url, params) in probes.items():
                resp = client.get(url, headers=headers, params=params)
                print(f"  {label} -> {describe(resp)}")
                if resp.status_code == 200 and "credit_grants" in url:
                    body = resp.json()
                    print("  available USD:", body.get("total_available"), "of", body.get("total_granted"))
    for a, b in (("Claude key 1", "Claude key 2"), ("GPT key 1", "GPT key 2")):
        if orgs.get(a) and orgs.get(b):
            print(f"{a} and {b}: {'SAME' if orgs[a] == orgs[b] else 'different'} organisation")


if __name__ == "__main__":
    main()
