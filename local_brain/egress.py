"""
Egress governance for AIIA.

Every cloud-bound call site asks authorize_egress() before dialing out.
Under AIIA_AIRGAP the decision is made locally — deny, except for the
explicit AIRGAP_ALLOWED_EGRESS allowlist (Voice Conductor / xai.realtime
ephemeral token mint), the opt-in fixed Slack capture receipt transport, or the
opt-in human-approved memory post to one allowlisted Slack channel.
Managed Leads reads have a separate opt-in limited to the fixed service host.
Denied attempts are still reported to
Sanction so the denial lands in the audit trail. Outside air-gap the
decision comes from Sanction's /authorize/tool endpoint and fails
closed when Sanction is configured: timeout, transport error, or any
non-allow response ⇒ deny. When Sanction is not configured (vanilla
OSS install), egress is allowed — governance must never break core
AIIA functionality.

A failure of the audit report itself never converts a deny into an
allow.
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass

import httpx

from local_brain.config import get_config
from local_brain.sanction import _client

logger = logging.getLogger("aiia.egress")

# Tool name → what it is for. Every cloud call site in the runtime is
# registered here; /health surfaces this list so an air-gapped install
# shows exactly which egress points are disabled.
EGRESS_POINTS = {
    "anthropic.messages": "journal distiller",
    "openai.messages": "journal distiller",
    "groq.messages": "journal distiller",
    "groq.whisper": "journal transcription",
    "slack.post": "Slack notify",
    "slack.capture_ack": "fixed local-memory save receipt (opt-in)",
    "slack.memory_post": "human-approved memory post to one allowlisted channel (opt-in)",
    "slack.file_fetch": "download of a file attached to a capture mention (opt-in)",
    "google.tts": "TTS synthesis",
    "anthropic.claude_code": "execution engine / story runner",
    "web.fetch": "research literature loop",
    "xai.realtime": "Voice Conductor ephemeral token",
    "typesafe.routing": "advisory agent-routing suggestion (opt-in)",
    "news.fetch": "fixed public market-news searches (opt-in)",
    "typesafe.signals": "public market-evidence screening (opt-in)",
    "managed_leads.read": "read-only account adapter at managed-leads.vercel.app (opt-in)",
}

PERMITTED_EGRESS = ["sanction control plane (metadata only)"]

# Static exception for Voice Conductor. Save receipts, memory posts and the
# routing advisor are each separately opt-in below; never add them here. General
# slack.post remains denied even when either Slack exception is enabled.
AIRGAP_ALLOWED_EGRESS = frozenset({"xai.realtime"})

_TIMEOUT = 5.0


def airgap_allows_tool(tool: str) -> bool:
    """True if this tool is on the air-gap exception allowlist."""
    return (
        tool in AIRGAP_ALLOWED_EGRESS
        or (tool == "slack.capture_ack" and os.getenv("AIIA_SLACK_ACK_ENABLED", "") == "1")
        or (tool == "slack.memory_post" and os.getenv("AIIA_SLACK_MEMORY_POST_ENABLED", "") == "1")
        # Files a person attached to a capture mention. Inbound to the Mini only;
        # nothing from the Mini is sent besides the bot token.
        or (tool == "slack.file_fetch" and os.getenv("AIIA_SLACK_FILE_CAPTURE_ENABLED", "") == "1")
        # Advisory routing. Off unless switched on, and the call site still
        # requires per-request consent from a human before it dials out.
        or (
            tool == "typesafe.routing"
            and os.getenv("AIIA_TYPESAFE_ENABLED", "").lower() in {"1", "true"}
        )
        or (tool == "news.fetch" and os.getenv("AIIA_NEWS_ENABLED", "") == "1")
        or (tool == "typesafe.signals" and os.getenv("AIIA_SIGNALS_ENABLED", "") == "1")
        or (
            tool == "managed_leads.read" and os.getenv("AIIA_MANAGED_LEADS_READ_ENABLED", "") == "1"
        )
    )


@dataclass
class EgressDecision:
    allowed: bool
    reason: str


def _egress_state(name: str, enabled: bool) -> str:
    if not enabled:
        return "sanction-governed"
    if airgap_allows_tool(name):
        return "airgap-allowlisted"
    return "disabled"


def airgap_status(config=None) -> dict:
    """Airgap block for /health — enabled flag + per-egress-point status."""
    cfg = config or get_config()
    enabled = bool(getattr(cfg, "airgap_enabled", False))
    permitted = list(PERMITTED_EGRESS)
    if enabled:
        for name in sorted(name for name in EGRESS_POINTS if airgap_allows_tool(name)):
            label = EGRESS_POINTS.get(name, name)
            permitted.append(f"{name} ({label}; airgap exception)")
    return {
        "enabled": enabled,
        "egress": {name: _egress_state(name, enabled) for name in EGRESS_POINTS},
        "permitted": permitted,
    }


def _payload(tool: str, server: str | None, airgap: bool) -> dict:
    payload: dict = {"tool": tool}
    if server:
        payload["server"] = server
    if airgap:
        payload["arguments"] = {"airgap": True}
    return payload


def _decide(status_code: int, data: dict) -> EgressDecision:
    if status_code == 200 and data.get("authorized") is True:
        return EgressDecision(True, "allowed by sanction")
    reason = data.get("code") or data.get("reason") or f"HTTP {status_code}"
    return EgressDecision(False, f"denied: {reason}")


def _airgap_decision(tool: str, server: str | None) -> EgressDecision | None:
    """Local air-gap decision, or None when air-gap is off (continue)."""
    # This adapter's opt-in is never a grant for arbitrary hosts, including
    # outside air-gap mode. The adapter additionally fixes GET-only API paths
    # and disables redirects; credentials bind reads to one server-side tenant.
    if tool == "managed_leads.read" and (
        not airgap_allows_tool(tool) or server != "managed-leads.vercel.app"
    ):
        report_denied_bg(tool, server)
        return EgressDecision(
            False, "denied: Managed Leads read scope not enabled or host mismatch"
        )
    if not get_config().airgap_enabled:
        return None
    if airgap_allows_tool(tool):
        return EgressDecision(True, f"allowed: air-gap exception ({tool})")
    report_denied_bg(tool, server)
    return EgressDecision(False, "denied: air-gap mode (AIIA_AIRGAP)")


async def authorize_egress(tool: str, server: str | None = None) -> EgressDecision:
    """Authorize a cloud egress attempt. Fail-closed when governed."""
    airgap = _airgap_decision(tool, server)
    if airgap is not None:
        return airgap
    sanction = _client()
    if sanction is None:
        return EgressDecision(True, "allowed: sanction not configured")
    api_url, api_key = sanction
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.post(
                f"{api_url}/authorize/tool",
                headers={"x-api-key": api_key, "Content-Type": "application/json"},
                json=_payload(tool, server, airgap=False),
            )
        data = resp.json() if "application/json" in resp.headers.get("content-type", "") else {}
        return _decide(resp.status_code, data)
    except Exception as exc:
        logger.warning("egress %s: sanction unreachable, failing closed: %s", tool, exc)
        return EgressDecision(False, f"denied: sanction unreachable ({type(exc).__name__})")


def authorize_egress_sync(tool: str, server: str | None = None) -> EgressDecision:
    """Sync variant for non-async call sites (CLI entry points)."""
    airgap = _airgap_decision(tool, server)
    if airgap is not None:
        return airgap
    sanction = _client()
    if sanction is None:
        return EgressDecision(True, "allowed: sanction not configured")
    api_url, api_key = sanction
    try:
        with httpx.Client(timeout=_TIMEOUT) as client:
            resp = client.post(
                f"{api_url}/authorize/tool",
                headers={"x-api-key": api_key, "Content-Type": "application/json"},
                json=_payload(tool, server, airgap=False),
            )
        data = resp.json() if "application/json" in resp.headers.get("content-type", "") else {}
        return _decide(resp.status_code, data)
    except Exception as exc:
        logger.warning("egress %s: sanction unreachable, failing closed: %s", tool, exc)
        return EgressDecision(False, f"denied: sanction unreachable ({type(exc).__name__})")


async def _report_denied(tool: str, server: str | None) -> None:
    """Post the denied attempt to Sanction for the audit trail. Fails silently."""
    sanction = _client()
    if sanction is None:
        return
    api_url, api_key = sanction
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            await client.post(
                f"{api_url}/authorize/tool",
                headers={"x-api-key": api_key, "Content-Type": "application/json"},
                json=_payload(tool, server, airgap=True),
            )
    except Exception as exc:
        logger.debug("egress audit report failed (suppressed): %s", exc)


def report_denied_bg(tool: str, server: str | None = None) -> None:
    """Schedule the audit report as a background task (sync-safe).

    With no running loop (CLI entry points) the report is posted
    synchronously, best-effort — still never blocking a deny on failure.
    """
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(_report_denied(tool, server))
    except RuntimeError:
        sanction = _client()
        if sanction is None:
            return
        api_url, api_key = sanction
        try:
            with httpx.Client(timeout=_TIMEOUT) as client:
                client.post(
                    f"{api_url}/authorize/tool",
                    headers={"x-api-key": api_key, "Content-Type": "application/json"},
                    json=_payload(tool, server, airgap=True),
                )
        except Exception as exc:
            logger.debug("egress audit report failed (suppressed): %s", exc)
