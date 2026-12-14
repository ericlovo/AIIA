"""One read-only public-evidence section for the configured private digest destination."""

import asyncio
import json
import logging
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from local_brain.command_center import daily_digest, slack_memory_posts
from local_brain.egress import EGRESS_POINTS, authorize_egress

logger = logging.getLogger("aiia.digest.leads")
HOST = "managed-leads.vercel.app"
URL = f"https://{HOST}/api/integrations/v1/digest-leads"
CONFIG = Path.home() / ".config" / "aiia" / "lead-brief.json"
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}")
FIELDS = {"accountId", "deliveryId", "candidateId", "source", "date", "name", "signal"}


def _settings(path):
    if not path.is_file():
        return None
    info = path.stat()
    if (
        path.is_symlink()
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
        or info.st_size > 16384
    ):
        raise ValueError
    config = json.loads(path.read_text())
    if (
        config["teamId"] != os.getenv("AIIA_SLACK_TEAM_ID")
        or config["channelId"] != slack_memory_posts.channel_id()
        or not isinstance(config["readers"], dict)
        or not 1 <= len(config["readers"]) <= 32
    ):
        raise ValueError
    for tenant, token in config["readers"].items():
        if not ID.fullmatch(tenant) or not re.fullmatch(r"mlbrief_[A-Za-z0-9_-]{43}", token):
            raise ValueError
    return config


def _validate(board, tenant, config):
    if (
        board["workspaceId"] != tenant
        or board["teamId"] != config["teamId"]
        or board["channelId"] != config["channelId"]
        or not isinstance(board["name"], str)
        or not isinstance(board["items"], list)
        or len(board["items"]) > 3
    ):
        raise ValueError
    today = datetime.now(ZoneInfo("America/Chicago")).date()
    for item in board["items"]:
        if set(item) != FIELDS or not all(isinstance(v, str) for v in item.values()):
            raise ValueError
        account, batch, candidate = item["accountId"], item["deliveryId"], item["candidateId"]
        if account:
            if not ID.fullmatch(account) or batch or candidate:
                raise ValueError
        elif not ID.fullmatch(batch) or not ID.fullmatch(candidate):
            raise ValueError
        if not today - timedelta(days=90) <= today.fromisoformat(item["date"]) <= today:
            raise ValueError
    return board


async def _read(client, tenant, token, config):
    try:
        decision = await authorize_egress("managed_leads.read", server=HOST)
        if not decision.allowed:
            return None
        async with client.stream(
            "GET", URL, headers={"Authorization": "Bearer " + token}
        ) as response:
            if (
                response.status_code != 200
                or "set-cookie" in response.headers
                or not response.headers.get("content-type", "").startswith("application/json")
            ):
                return None
            body = bytearray()
            async for data in response.aiter_bytes():
                body.extend(data)
                if len(body) > 32768:
                    return None
            return _validate(json.loads(body), tenant, config)
    except (ValueError, KeyError, TypeError, AttributeError, httpx.HTTPError):
        return None


async def _read_all(config, transport):
    boards = []
    async with httpx.AsyncClient(
        timeout=6, follow_redirects=False, trust_env=False, transport=transport
    ) as client:
        # A cookie from one response must never travel with another tenant's read.
        for tenant, token in config["readers"].items():
            client.cookies.clear()
            board = await _read(client, tenant, token, config)
            if board:
                boards.append(board)
    return boards


async def load_lines(*, transport=None):
    """An absent or failed connection must never prevent the ordinary digest."""
    if (
        not slack_memory_posts.configured()
        or "managed_leads.read" not in EGRESS_POINTS
        or os.getenv("AIIA_MANAGED_LEADS_READ_ENABLED") != "1"
    ):
        return []
    try:
        config = _settings(CONFIG)
        if not config:
            return []
        boards = await asyncio.wait_for(_read_all(config, transport), timeout=16)
        if len(boards) != len(config["readers"]):
            logger.warning(
                "digest lead reads incomplete (%d/%d)", len(boards), len(config["readers"])
            )
        return daily_digest.lead_lines(boards)
    except Exception:
        logger.warning("digest lead highlights unavailable")
        return []
