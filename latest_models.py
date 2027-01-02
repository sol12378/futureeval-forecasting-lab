"""Keep the bot on the newest Claude Opus and GPT Sol without an edit for every release.

Neither provider offers an alias that always points to the newest model, so their public model lists are
read before a forecast. A model newer than the pinned one is used only if it is in the same family, litellm
knows its price, it costs at most MAX_PRICE_RATIO times the pinned one, and a one-word trial call with the
bot's own settings works. Otherwise the pinned model stays. A model set by repository variable is never changed.
"""
from __future__ import annotations

import asyncio
import os
import re
from typing import Mapping

FAMILIES = {
    "anthropic": (re.compile(r"claude-opus-(\d{1,2})-(\d{1,2})"), ("CLAUDE_MODEL", "CLAUDE_RESEARCH_MODEL")),
    "openai": (re.compile(r"gpt-(\d{1,2})(?:\.(\d{1,2}))?-sol"), ("GPT_MODEL", "GPT_FORECAST_MODEL", "GPT_RESEARCH_MODEL")),
}
URLS = {"anthropic": "https://api.anthropic.com/v1/models?limit=1000", "openai": "https://api.openai.com/v1/models"}
TRIAL_ROLES = {"anthropic": ("default", "claude_researcher"), "openai": ("gpt_forecaster", "gpt_researcher", "parser")}
MAX_PRICE_RATIO = 1.5
SWITCH = "MODEL_AUTO_LATEST"


def version(provider: str, model: str) -> tuple[int, int] | None:
    found = FAMILIES[provider][0].fullmatch(model.split("/", 1)[-1])
    return (int(found[1]), int(found[2] or 0)) if found else None


def newest(provider: str, ids: list[str]) -> str | None:
    known = [(version(provider, i), i) for i in ids if version(provider, i)]
    return max(known)[1] if known else None


def list_models(provider: str) -> list[str]:
    import httpx

    key = os.environ["ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY"]  # gitleaks:allow
    headers = ({"x-api-key": key, "anthropic-version": "2023-06-01"} if provider == "anthropic"
               else {"Authorization": f"Bearer {key}"})
    response = httpx.get(URLS[provider], headers=headers, timeout=20)
    response.raise_for_status()
    return [str(m["id"]) for m in response.json()["data"]]


def affordable(candidate: str, pinned: str) -> bool:
    import litellm

    new, old = litellm.model_cost.get(candidate), litellm.model_cost.get(pinned)
    if not new or not old:
        return False
    return all(0 < new.get(k, 0) <= MAX_PRICE_RATIO * old[k] for k in ("input_cost_per_token", "output_cost_per_token"))


def candidates(env: Mapping[str, str], pinned: Mapping[str, str], lister=list_models) -> tuple[dict[str, str], list[str]]:
    """{provider: newer model} plus notes. `pinned` maps provider -> the model used now."""
    found, notes = {}, []
    if str(env.get(SWITCH, "") or "true").strip().lower() == "false":
        return found, notes
    for provider, (_pattern, names) in FAMILIES.items():
        if any(str(env.get(n, "") or "").strip() for n in names):
            continue  # the owner chose a model by variable
        now = pinned[provider].split("/", 1)[-1]
        try:
            best = newest(provider, lister(provider))
        except Exception as exc:  # noqa: BLE001 - the pinned model keeps working
            notes.append(f"Model list of {provider} unavailable ({type(exc).__name__}); using {now}")
            continue
        if best is None or version(provider, best) <= (version(provider, now) or (0, 0)):
            continue
        if not affordable(best, now):
            notes.append(f"NEWER_MODEL_WAITING: {best} has no known price or costs over {MAX_PRICE_RATIO}x; using {now}")
            continue
        found[provider] = f"{provider}/{best}"
    return found, notes


def adopt(env: Mapping[str, str], pinned: Mapping[str, str], build, lister=list_models) -> tuple[dict, dict[str, str], list[str]]:
    """Try each newer model. Returns (llms to replace, {provider: model}, notes).

    `build(overrides)` returns the bot's llm config with those model variables set.
    """
    found, notes = candidates(env, pinned, lister)
    llms, used = {}, {}
    for provider, model in found.items():
        try:
            config = build({name: model for name in FAMILIES[provider][1]})

            async def trial():
                await asyncio.gather(*(config[role].invoke("Reply with the single word OK.") for role in TRIAL_ROLES[provider]))

            asyncio.run(trial())
        except Exception as exc:  # noqa: BLE001 - never lose a forecast to a model change
            notes.append(f"NEWER_MODEL_REJECTED: {model} failed its trial call ({type(exc).__name__}); using {pinned[provider]}")
            continue
        roles = TRIAL_ROLES[provider] + (("summarizer",) if provider == "openai" else ())
        llms.update({role: config[role] for role in roles})
        used[provider] = model
        notes.append(f"NEWER_MODEL_IN_USE: {model} (pinned: {pinned[provider]})")
    return llms, used, notes
