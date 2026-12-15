"""Export human-approved Studio packets to the Managed Leads *shadow* ledger.

Shadow only: unconfirmed identity, pending decision, no contacts, no approval.
Disabled unless the bot has managed_leads.export.enabled and
AIIA_MANAGED_LEADS_EXPORT_ENABLED=1. Never called unless both gates pass.
"""

from __future__ import annotations

import asyncio
import json
import os
from uuid import NAMESPACE_URL, uuid5

from local_brain.egress import authorize_egress
from local_brain.scripts.submit_research_shadow import RunnerClient, RunnerClientError

EXPORT_STATUS = "research_next"
STUDIO_RUNNER_PREFIX = "aiia-studio-"
MANAGED_LEADS_HOST = "managed-leads.vercel.app"
EXPORT_TICK_CAP = 5


def export_flag_enabled():
    return os.getenv("AIIA_MANAGED_LEADS_EXPORT_ENABLED", "") == "1"


def _clip(value, limit):
    text = str(value or "")
    return text[:limit]


def build_live_submission(assignment, job, index, packet, *, tenant_id):
    """assignment: dict from RunnerClient.assignment(); packet: stored proposal."""
    if not isinstance(assignment, dict) or assignment.get("workspaceId") != tenant_id:
        raise KeyError("workspace")
    judgments = packet["judgments"]
    supported = (
        judgments["claim_supported"]["noul"] >= 0.8
        and judgments["disposition"]["choice"] == "research"
    )
    key = str(
        uuid5(
            NAMESPACE_URL,
            json.dumps([assignment["workspaceId"], "aiia-studio", job["id"], index]),
        )
    )
    retrieved = packet["provenance"]["processed_at"]
    signals = packet.get("market_signals") or []
    quote = ""
    if isinstance(signals, list) and signals and isinstance(signals[0], dict):
        quote = _clip(signals[0].get("quote"), 8000)
    signal = _clip((packet.get("signals") or ["signal"])[0], 4000) or "signal"
    source_url = packet["source_url"]
    candidate = {
        "id": "studio-" + key[:12],
        "org": _clip(packet["organization"], 200),
        "segment": _clip(job.get("segment") or packet.get("segment"), 200),
        "whyFit": _clip(
            "Studio research packet; awaiting evidence review. Signal: "
            + (packet.get("signals") or ["unspecified"])[0],
            8000,
        ),
        "identityStatus": "unknown",
        "decision": "pending",
        "gaps": [
            "Identity, territory and contact route need human verification",
            "Event date not asserted by the Studio (precision: unknown)",
        ],
        "claims": [
            {
                "signalType": "studio-signal",
                "text": signal,
                "sourceUrl": source_url,
                "excerpt": quote,
                "eventDate": None,
                "eventDatePrecision": "unknown",
                "publicationDate": None,
                "publicationDatePrecision": "unknown",
                "retrievedAt": retrieved,
            }
        ],
        "contacts": [],
        "routingTrail": {
            "schemaVersion": 1,
            "mode": "live",
            "triageTier": "qwen-local",
            "triageVerdict": "advance",
            "triageReason": (
                "Local Qwen extracted this organization and quote from the cited public source."
            ),
            "judgeModel": _clip(packet["judgment_model"], 80),
            "judgeVerdict": "support" if supported else "abstain",
            "judgeReason": (
                f"Jev disposition={judgments['disposition']['choice']}; "
                f"claim_supported={judgments['claim_supported']['noul']:.2f}"
            ),
            "sourceUrl": source_url,
            "retrievedAt": retrieved,
            "freshnessLabel": "retrieved " + retrieved[:10],
            "labeled": (
                "Live Agent Studio run; approved by a human on the Studio Desk before export"
            ),
        },
    }
    return {
        "schemaVersion": 1,
        "mode": "shadow",
        "idempotencyKey": key,
        "assignmentRevision": assignment["assignmentRevision"],
        "source": {
            "schemaVersion": 1,
            "id": "studio-" + key,
            "name": "Agent Studio packet",
            "brief": assignment["brief"],
            "candidates": [candidate],
        },
    }


def _submit(bot, job, index, packet):
    cfg = (bot.get("managed_leads") or {}).get("export") or {}
    with RunnerClient.from_file(cfg["credential_file"], bot["tenant_id"]) as client:
        if not str(getattr(client, "_runner", "")).startswith(STUDIO_RUNNER_PREFIX):
            raise RunnerClientError("invalid_private_credentials")
        assignment = client.assignment()
        envelope = build_live_submission(assignment, job, index, packet, tenant_id=bot["tenant_id"])
        _status, body = client.submit(envelope)
        receipt = body["receipt"]
        return {
            "status": "exported",
            "receipt_id": receipt["receiptId"],
            "replayed": bool(body.get("replayed", False)),
        }


async def export_packet(bot, job, index, packet):
    cfg = (bot.get("managed_leads") or {}).get("export") or {}
    if cfg.get("enabled") is not True:
        return {"status": "disabled"}
    decision = await authorize_egress("managed_leads.runner", server=MANAGED_LEADS_HOST)
    if not decision.allowed:
        return {"status": "egress_denied"}
    try:
        return await asyncio.to_thread(_submit, bot, job, index, packet)
    except (RunnerClientError, KeyError, OSError, TypeError, ValueError):
        return {"status": "export_failed"}
