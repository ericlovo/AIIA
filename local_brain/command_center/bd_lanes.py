"""Per-lane BD research helpers: query families, offer-fit, sources, and yield.

Importing this module starts no work and opens no sockets. Bots only propose;
nothing here writes outreach, CRM, or Managed Leads records.
"""

from __future__ import annotations

YIELD_KEYS = ("proposed", "inconclusive", "rejected", "failed", "accepted")
DISPLAY_NAME_MAX = 80

SRG_HEALTHCARE = "srg-healthcare"

ALLOWED_SEGMENTS = frozenset(
    {
        "healthcare",
        "pe-technical-diligence",
        "alumni-associations",
        "client-bd",
        SRG_HEALTHCARE,
    }
)

RESEARCH_SEGMENTS = frozenset(
    {
        "healthcare",
        "pe-technical-diligence",
        "alumni-associations",
        SRG_HEALTHCARE,
    }
)

CLIENT_RESEARCH_SEGMENTS = frozenset(
    {
        "healthcare",
        "pe-technical-diligence",
        "alumni-associations",
    }
)

SRG_HEALTHCARE_QUERY = (
    '("digital health" OR healthtech OR "health tech") '
    "(startup OR vendor OR platform) "
    "(EHR OR FHIR OR HITRUST OR CTO OR interoperability OR hiring)"
)

# Trigger families for Google News RSS (news.fetch). Rotated one per completed job.
DEFAULT_QUERY_FAMILIES = (
    {
        "id": "funding-ehr",
        "label": "funding + EHR integrations",
        "terms": [
            "series A",
            "series B",
            "seed funding",
            "EHR integration",
            "FHIR",
            "HL7",
        ],
    },
    {
        "id": "hitrust-soc2",
        "label": "HITRUST or SOC 2 in progress",
        "terms": ["HITRUST", "SOC 2", "in progress", "certification"],
    },
    {
        "id": "new-cto",
        "label": "new CTO",
        "terms": ["new CTO", "chief technology officer", "appoints CTO", "names CTO"],
    },
    {
        "id": "integration-hiring",
        "label": "integration-engineer hiring",
        "terms": ["integration engineer", "hiring", "FHIR", "HL7", "EHR"],
    },
    {
        "id": "cms-0057",
        "label": "CMS-0057-F interoperability",
        "terms": ["CMS-0057-F", "interoperability", "prior authorization", "FHIR"],
    },
)

DEFAULT_OFFERS = (
    {
        "id": "ehr_fhir_hl7",
        "name": "EHR/FHIR/HL7 integration",
        "triggers": ("ehr", "fhir", "hl7", "cms-0057", "interoperability"),
    },
    {
        "id": "hitrust_engineering",
        "name": "HIPAA/HITRUST-first engineering",
        "triggers": ("hitrust", "hipaa", "soc 2", "soc2"),
    },
    {
        "id": "agentic_workflow",
        "name": "Agentic workflow automation with governance",
        "triggers": ("workflow", "agentic", "automation", "prior authorization"),
    },
    {
        "id": "ai_custom_builds",
        "name": "AI-forward custom builds",
        "triggers": ("ai-forward", "artificial intelligence", "llm", "machine learning"),
    },
    {
        "id": "cloud_modernization",
        "name": "Cloud modernization",
        "triggers": ("cloud", "aws", "azure", "modernization"),
    },
    {
        "id": "fractional_cto_caio",
        "name": "Fractional CTO/CAIO",
        "triggers": ("new cto", "chief technology", "chief ai", "caio"),
    },
    {
        "id": "production_readiness",
        "name": "Production Readiness Review",
        "triggers": ("production readiness", "hitrust", "soc 2", "in progress"),
    },
    {
        "id": "workflow_sprint",
        "name": "Workflow Automation Sprint",
        "triggers": ("workflow", "sprint", "automation", "integration engineer"),
    },
)

SCORING_HINTS = {
    SRG_HEALTHCARE: (
        "ehr",
        "fhir",
        "hl7",
        "hitrust",
        "soc 2",
        "soc2",
        "cms-0057",
        "interoperability",
        "integration engineer",
        "new cto",
        "series a",
        "series b",
        "funding",
        "workflow",
        "hipaa",
    ),
}

# google_news_rss uses the existing news.fetch exception. Everything else stays
# data_unavailable: new egress, a paid API, or a new key would be required.
SOURCE_ADAPTERS = {
    "google_news_rss": {
        "status": "available_when_news_enabled",
        "egress": "news.fetch",
        "host": "news.google.com",
        "detail": (
            "Funding, HITRUST/SOC 2, new-CTO, hiring, and CMS-0057-F mentions "
            "via Google News RSS. Headlines are not job-board rows or cap-table facts."
        ),
    },
    "job_boards": {
        "status": "data_unavailable",
        "reason": "job_board_fetch_requires_new_egress",
        "detail": (
            "Greenhouse, Lever, LinkedIn, and Indeed job pages need web.fetch or a "
            "jobs API key. AIRGAP_ALLOWED_EGRESS must not widen; no new keys."
        ),
    },
    "funding_databases": {
        "status": "data_unavailable",
        "reason": "funding_api_requires_new_key",
        "detail": (
            "Crunchbase, PitchBook, and similar funding APIs need a paid key and "
            "new egress. SEC EDGAR would need web.fetch. Not enabled."
        ),
    },
}

EMPTY_YIELD = {key: 0 for key in YIELD_KEYS}


def empty_yield():
    return dict(EMPTY_YIELD)


def _clean_lane_label(value):
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    if not text or len(text) > DISPLAY_NAME_MAX:
        return None
    return text


def fallback_lane_label(bot_id, name=None):
    """Repo-safe label. Healthcare lanes include bot id so they cannot collapse."""
    ident = bot_id.strip() if isinstance(bot_id, str) else ""
    if ident and "healthcare" in ident.casefold():
        return f"Healthcare ({ident})"[:DISPLAY_NAME_MAX]
    cleaned = _clean_lane_label(name)
    return cleaned or ident or "Research lane"


def resolve_lane_label(*, bot_id, bot=None, icp=None, name=None):
    """Private display_name/label, then a distinct fallback. Never uses customer names."""
    record = bot if isinstance(bot, dict) else {}
    profile = icp if isinstance(icp, dict) else {}
    for value in (
        record.get("display_name"),
        record.get("label"),
        profile.get("display_name"),
        profile.get("label"),
    ):
        cleaned = _clean_lane_label(value)
        if cleaned:
            return cleaned
    roster_name = name if name is not None else record.get("name")
    return fallback_lane_label(bot_id, roster_name)


def lane_option_label(label, *, enabled=True):
    text = label if isinstance(label, str) and label.strip() else "Research lane"
    return text if enabled else f"{text} · disabled"


def display_label_error(data, *keys):
    """Return the first invalid optional display_name/label key, else None."""
    if not isinstance(data, dict):
        return None
    for key in keys:
        if key not in data:
            continue
        value = data.get(key)
        if _clean_lane_label(value) is None:
            return key
    return None


def offers_from_icp(icp):
    if not isinstance(icp, dict):
        return list(DEFAULT_OFFERS)
    raw = icp.get("offers")
    if not isinstance(raw, list) or not raw:
        return list(DEFAULT_OFFERS)
    offers = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        offer_id = item.get("id")
        triggers = item.get("triggers")
        if not isinstance(name, str) or not name.strip():
            continue
        if not isinstance(offer_id, str) or not offer_id.strip():
            continue
        if not isinstance(triggers, list):
            continue
        terms = tuple(
            term.strip().casefold() for term in triggers if isinstance(term, str) and term.strip()
        )
        if not terms:
            continue
        offers.append({"id": offer_id.strip(), "name": name.strip(), "triggers": terms})
    return offers or list(DEFAULT_OFFERS)


def offer_fit_for(extraction, icp=None, family_id=None):
    """Map public evidence onto a named offer. Never invents a company or buyer."""
    if not isinstance(extraction, dict):
        return None
    blob = " ".join(
        str(extraction.get(key) or "") for key in ("signal", "quote", "organization")
    ).casefold()
    family = family_id.casefold() if isinstance(family_id, str) and family_id.strip() else ""
    if family:
        blob = f"{blob} {family.replace('-', ' ').replace('_', ' ')}"
    ranked = []
    for offer in offers_from_icp(icp):
        hits = [term for term in offer["triggers"] if term in blob]
        if hits:
            ranked.append((len(hits), offer, hits))
    if not ranked:
        return {
            "offer": None,
            "offer_id": None,
            "reason": "No configured offer matched the public signal; human review still required.",
            "family": family_id if isinstance(family_id, str) else None,
        }
    ranked.sort(key=lambda item: (-item[0], item[1]["id"]))
    _, offer, hits = ranked[0]
    shown = ", ".join(hits[:4])
    return {
        "offer": offer["name"],
        "offer_id": offer["id"],
        "reason": f"Public evidence mentions {shown}, which maps to {offer['name']}.",
        "family": family_id if isinstance(family_id, str) else None,
    }


def public_offer_fit(value):
    if not isinstance(value, dict):
        return None
    offer = value.get("offer")
    reason = value.get("reason")
    offer = None if not isinstance(offer, str) or not offer.strip() else offer.strip()[:200]
    reason = None if not isinstance(reason, str) or not reason.strip() else reason.strip()[:400]
    if offer is None and reason is None:
        return None
    family = value.get("family")
    offer_id = value.get("offer_id")
    return {
        "offer": offer,
        "offer_id": offer_id.strip()[:80]
        if isinstance(offer_id, str) and offer_id.strip()
        else None,
        "reason": reason,
        "family": family.strip()[:80] if isinstance(family, str) and family.strip() else None,
    }


def lane_source_status(bot, *, news_enabled=False):
    """Snapshot projection: which adapters this bot can actually hit."""
    requested = bot.get("sources") if isinstance(bot, dict) else None
    names = []
    if isinstance(requested, list):
        for item in requested:
            if isinstance(item, str) and item.strip():
                names.append(item.strip())
    if not names:
        names = ["google_news_rss"]
    rows = []
    for name in names:
        spec = SOURCE_ADAPTERS.get(name)
        if spec is None:
            alias = {
                "market_news": "google_news_rss",
                "lead_signals": "google_news_rss",
            }.get(name)
            spec = SOURCE_ADAPTERS.get(alias) if alias else None
            adapter = alias or name
        else:
            adapter = name
        if spec is None:
            rows.append(
                {
                    "id": name,
                    "status": "data_unavailable",
                    "reason": "unknown_source_adapter",
                    "detail": "This source is not a configured BD adapter.",
                }
            )
            continue
        status = spec["status"]
        if adapter == "google_news_rss":
            status = "available" if news_enabled else "data_unavailable"
        row = {
            "id": adapter,
            "status": status,
            "detail": spec.get("detail", ""),
        }
        if spec.get("reason") and status == "data_unavailable":
            row["reason"] = spec["reason"]
        if spec.get("egress"):
            row["egress"] = spec["egress"]
        rows.append(row)
    for extra in ("job_boards", "funding_databases"):
        if extra in names:
            continue
        spec = SOURCE_ADAPTERS[extra]
        rows.append(
            {
                "id": extra,
                "status": spec["status"],
                "reason": spec["reason"],
                "detail": spec["detail"],
            }
        )
    return rows


def scoring_terms(segment):
    return SCORING_HINTS.get(segment)


def format_lane_yield_line(bot_id, counts, *, enabled=True):
    if counts == "data_unavailable":
        return f"- {bot_id} · data_unavailable"
    if not enabled and not any(counts.get(key) for key in YIELD_KEYS):
        return f"- {bot_id} · disabled"
    parts = [f"{counts.get(key, 0)} {key}" for key in YIELD_KEYS]
    return f"- {bot_id} · " + ", ".join(parts)


def format_bd_yield_section(lanes, *, unavailable=False):
    lines = ["BD research"]
    if unavailable or lanes == "data_unavailable":
        lines.append("- data_unavailable")
        return lines
    if not isinstance(lanes, dict) or not lanes:
        lines.append("- none")
        return lines
    for bot_id, row in lanes.items():
        if not isinstance(bot_id, str) or not bot_id.strip():
            continue
        if not isinstance(row, dict):
            continue
        enabled = row.get("enabled", True)
        counts = {key: int(row.get(key, 0) or 0) for key in YIELD_KEYS}
        lines.append(format_lane_yield_line(bot_id.strip(), counts, enabled=bool(enabled)))
    if len(lines) == 1:
        lines.append("- none")
    return lines
