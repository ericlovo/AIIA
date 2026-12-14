"""Offline checks of the opt-in, destination-bound lead reader."""

import json
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, call
from zoneinfo import ZoneInfo

import httpx
import pytest

from local_brain.command_center import lead_digest
from local_brain.egress import EgressDecision

URL = "https://managed-leads.vercel.app/api/integrations/v1/digest-leads"
TEAM = "TSYNTHETIC"
CHANNEL = "CSYNTHETIC"
FIRST = "mlbrief_" + "a" * 43
SECOND = "mlbrief_" + "b" * 43
BOT = "synthetic-bot-token"


def day(offset=0):
    return (datetime.now(ZoneInfo("America/Chicago")).date() + timedelta(days=offset)).isoformat()


def board(tenant="synthetic-one"):
    return {
        "workspaceId": tenant,
        "teamId": TEAM,
        "channelId": CHANNEL,
        "name": "Synthetic workspace",
        "items": [
            {
                "accountId": "account-one",
                "deliveryId": "",
                "candidateId": "",
                "name": "Synthetic organization",
                "signal": "The council approved an expansion.",
                "source": "https://public.example.org/announcement",
                "date": day(),
            }
        ],
    }


def configure(path, **overrides):
    config = {"teamId": TEAM, "channelId": CHANNEL, "readers": {"synthetic-one": FIRST}}
    path.write_text(json.dumps({**config, **overrides}))
    path.chmod(0o600)


@pytest.fixture
def reader(monkeypatch, tmp_path):
    path = tmp_path / "brief.json"
    configure(path)
    monkeypatch.setattr(lead_digest, "CONFIG", path)
    monkeypatch.setattr(lead_digest, "EGRESS_POINTS", {"managed_leads.read": "synthetic"})
    gate = AsyncMock(return_value=EgressDecision(True, "synthetic"))
    monkeypatch.setattr(lead_digest, "authorize_egress", gate)
    monkeypatch.setenv("AIIA_MANAGED_LEADS_READ_ENABLED", "1")
    monkeypatch.setenv("AIIA_SLACK_TEAM_ID", TEAM)
    monkeypatch.setenv("AIIA_SLACK_MEMORY_POST_ENABLED", "1")
    monkeypatch.setenv("AIIA_SLACK_MEMORY_POST_CHANNEL_ID", CHANNEL)
    monkeypatch.setenv("AIIA_SLACK_BOT_TOKEN", BOT)
    return gate


async def exercise(*responses):
    requests = []

    def respond(request):
        requests.append(request)
        if len(requests) > len(responses):
            return httpx.Response(500)
        response = responses[len(requests) - 1]
        if isinstance(response, Exception):
            raise response
        return response

    lines = await lead_digest.load_lines(transport=httpx.MockTransport(respond))
    return lines, requests


@pytest.mark.parametrize(
    "disabled",
    [
        "AIIA_MANAGED_LEADS_READ_ENABLED",
        "AIIA_SLACK_MEMORY_POST_ENABLED",
        "AIIA_SLACK_BOT_TOKEN",
        "AIIA_SLACK_TEAM_ID",
        "AIIA_SLACK_MEMORY_POST_CHANNEL_ID",
        "unregistered",
    ],
)
async def test_requires_all_opt_ins_and_registered_exception(reader, monkeypatch, disabled):
    if disabled == "unregistered":
        monkeypatch.setattr(lead_digest, "EGRESS_POINTS", {})
    else:
        monkeypatch.delenv(disabled)
    assert await exercise() == ([], [])
    reader.assert_not_awaited()


@pytest.mark.parametrize(
    "invalid", ["missing", "mode", "symlink", "json", "team", "channel", "key"]
)
async def test_config_must_be_private_and_bound_to_slack(reader, invalid, caplog):
    path = lead_digest.CONFIG
    if invalid == "missing":
        path.unlink()
    elif invalid == "mode":
        path.chmod(0o640)
    elif invalid == "symlink":
        target = path.rename(path.with_suffix(".other"))
        path.symlink_to(target)
    elif invalid == "json":
        path.write_text("{" + FIRST)
    elif invalid == "team":
        configure(path, teamId="TDIFFERENT")
    elif invalid == "channel":
        configure(path, channelId="CDIFFERENT")
    else:
        configure(path, readers={"synthetic-one": FIRST + "invalid"})
    assert await exercise() == ([], [])
    reader.assert_not_awaited()
    assert FIRST not in caplog.text


async def test_egress_denial_prevents_any_request(reader):
    reader.return_value = EgressDecision(False, "synthetic denial")
    assert await exercise() == ([], [])
    reader.assert_awaited_once_with("managed_leads.read", server="managed-leads.vercel.app")


@pytest.mark.parametrize("field", ["workspaceId", "teamId", "channelId"])
async def test_response_must_match_requested_workspace_and_destination(reader, field):
    payload = board()
    payload[field] = "different"
    lines, requests = await exercise(httpx.Response(200, json=payload))
    assert len(requests) == 1 and lines == []


@pytest.mark.parametrize(
    "malformed",
    [
        {"unexpectedContactField": "excluded"},
        {"name": None},
        {"date": day(-92)},
        {"date": day(2)},
        {"date": "invalid"},
        {"accountId": ""},
        {"accountId": "invalid/id"},
        {"deliveryId": "batch", "candidateId": "mixed"},
    ],
)
async def test_malformed_item_rejects_entire_board(reader, malformed):
    payload = board()
    payload["items"].append({**payload["items"][0], **malformed})
    lines, requests = await exercise(httpx.Response(200, json=payload))
    assert len(requests) == 1 and lines == []


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(302, headers={"Location": "https://other.example.org/"}),
        httpx.Response(403, text=FIRST),
        httpx.Response(200, text=json.dumps(board())),
        httpx.Response(200, content=b"{", headers={"Content-Type": "application/json"}),
        httpx.Response(200, json={**board(), "name": "x" * 32769}),
        httpx.Response(200, json={**board(), "items": board()["items"] * 4}),
        httpx.ReadTimeout(FIRST),
    ],
)
async def test_failure_is_quiet_and_never_follows_redirects(reader, response, caplog):
    lines, requests = await exercise(response)
    assert lines == [] and len(requests) == 1
    assert str(requests[0].url) == URL
    assert FIRST not in caplog.text


async def test_partial_success_isolated_cookies_and_one_fixed_get_per_tenant(reader, caplog):
    configure(lead_digest.CONFIG, readers={"synthetic-one": FIRST, "synthetic-two": SECOND})
    second = board("synthetic-two")
    second["items"][0].update(accountId="", deliveryId="batch", candidateId="candidate")
    lines, requests = await exercise(
        httpx.Response(200, json=board(), headers={"Set-Cookie": "private=synthetic; Path=/"}),
        httpx.Response(200, json=second),
    )
    assert (
        reader.await_args_list
        == [call("managed_leads.read", server="managed-leads.vercel.app")] * 2
    )
    assert len(requests) == 2
    for request, token in zip(requests, [FIRST, SECOND], strict=True):
        assert request.method == "GET" and str(request.url) == URL
        assert not request.url.query and not request.content
        assert request.headers["authorization"] == "Bearer " + token
        assert "cookie" not in request.headers and "x-integration-client" not in request.headers
        assert BOT not in str(request.headers.raw)
    assert len(lines) == 1 and "workspace=synthetic-two#" in lines[0]
    assert "batch" in lines[0] and "candidate" in lines[0]
    assert "synthetic-one" not in lines[0] and "(1/2)" in caplog.text
    for value in (FIRST, SECOND, BOT, "private=synthetic"):
        assert value not in lines[0] and value not in caplog.text
