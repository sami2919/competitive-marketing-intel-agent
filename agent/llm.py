"""LLM client helpers — prompt loading + real-client factory.

Prompts live in versioned files under agent/prompts/, never inline (CLAUDE.md §14).
load_prompt strips the leading HTML-comment metadata block so the model only sees
the prompt body, while the version stays recorded in the run trace / Claim.extracted_by.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

PROMPTS_DIR = Path(__file__).parent / "prompts"

# Combined thinking + text budget for a single model response. Fine for short
# tool calls; prose-only synthesis uses create_text, which disables thinking so
# the full budget is available for the brief itself.
MAX_TOKENS = 4096

# Long-form prose budget for the synthesis + grounding-retry calls (create_text).
# The v2.2 brief (so-what box + per-winner "why it persists" clauses + the three-way
# distinction in What Changed Recently) is longer than the v2.1 brief; 4096 truncated
# it mid-section (stop_reason="max_tokens" silently dropped Rippling-relevance +
# Unverified signals). 8192 gives headroom; thinking is disabled in create_text so the
# whole budget is text. Output tokens are cheap and this is one call per run.
SYNTHESIS_MAX_TOKENS = 8192


def text_of(resp: Any) -> str:
    """First text block of a model response, or '' when none (e.g. a tool_use-only reply)."""
    for block in resp.content:
        if getattr(block, "type", None) == "text":
            return block.text
    return ""


def tool_uses_of(resp: Any) -> list[Any]:
    return [b for b in resp.content if getattr(b, "type", None) == "tool_use"]


def create(client: Any, model: str, system: Any, messages: list, tools: list[dict]) -> Any:
    """Model call with tools offered — the orchestrator's plan/act loop."""
    return client.messages.create(
        model=model, max_tokens=MAX_TOKENS, system=system, messages=messages, tools=tools
    )


def create_text(
    client: Any, model: str, system: Any, messages: list, max_tokens: int = MAX_TOKENS
) -> Any:
    """Prose-only call: no tools offered, extended thinking disabled.

    Used for the explicit synthesis call and grounding retries — research is complete,
    so the model must write text, not emit a ``tool_use`` block. With ``tools`` present
    the model can legally respond with a tool call instead of the brief, which yields an
    empty ``text_of(resp)`` and a blank brief (observed in a live Gusto run). Passing
    ``tools=[]`` forces a text response.

    ``thinking={"type":"disabled"}`` is the load-bearing part. Claude Sonnet-5 emits
    thinking blocks by default, and ``max_tokens`` is the *combined* thinking + text
    budget. For long-form synthesis the thinking can consume the entire 4096-token cap
    (``stop_reason="max_tokens"``, zero text blocks produced) — the brief comes back
    empty. Disabling thinking makes the response pure text within the cap, cheaper (no
    thinking tokens billed), and deterministic — the brief is no longer at the mercy of
    how long the model happened to think. The system-prompt cache still hits.

    ``max_tokens`` defaults to MAX_TOKENS (tool-call-sized); callers writing the full
    brief pass SYNTHESIS_MAX_TOKENS so a long v2.2 brief does not truncate mid-section.
    """
    return client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
        tools=[],
        thinking={"type": "disabled"},
    )


def load_prompt(name: str) -> str:
    """Read agent/prompts/{name}.md and strip the leading <!-- ... --> metadata block."""
    text = (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8")
    if text.lstrip().startswith("<!--"):
        end = text.find("-->")
        if end != -1:
            text = text[end + 3 :].lstrip()
    return text


def make_client(api_key: str, base_url: str | None = None) -> Any:
    """Create the real Anthropic client. Lazy import so no-key tests don't require it.

    Pins base_url to https://api.anthropic.com by default. The SDK would otherwise
    inherit ANTHROPIC_BASE_URL from the shell — which in a Claude-Code-via-Fireworks
    session points at Fireworks and 401s a real Anthropic key (the key was always valid;
    the endpoint was wrong). Override only with an explicit project env var
    (INTEL_ANTHROPIC_BASE_URL) when a proxy is intentionally used.
    """
    import anthropic  # local import: keeps the module importable without the SDK installed

    if base_url is None:
        base_url = os.environ.get("INTEL_ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    return anthropic.Anthropic(api_key=api_key, base_url=base_url)
