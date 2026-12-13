"""Flagged Desk export to the Managed Leads shadow ledger. No live network."""

import asyncio
import copy
import hashlib
import json
from uuid import NAMESPACE_URL, uuid5

import httpx
import pytest

from local_brain.command_center.bd_conductor import CONFIG_PATH, BDConductor
from local_brain.command_center.bd_ml_export import build_live_submission, export_packet
from local_brain.command_center.bd_service import BDService
from local_brain.command_center.research_shadow_contract import _normalized
from local_brain.egress import EgressDecision
from local_brain.scripts.submit_research_shadow import BASE_URL, RunnerClient

TOKEN = "fake-test-only-credential-not-for-production-001"
WORKSPACE = "workspace-export-test"
RUNNER = "aiia-studio-test"


def sample_packet():
    return {
        "organization": "Synthetic Orchard",
        "segment": "healthcare",
        "source_url": "https://example.org/synthetic-bd",
        "signals": ["a new outpatient clinic"],
        "market_signals": [
            {
                "text": "a new outpatient clinic",
                "quote": "Synthetic Orchard announces a new outpatient clinic.",
            }
        ],
        "provenance": {"processed_at": "2026-01-01T00:00:00+00:00"},
        "judgment_model": "jev-latest",
        "judgments": {
            "disposition": {"choice": "research"},
            "claim_supported": {"noul": 0.91},
        },
    }


def assignment_body(workspace=WORKSPACE, extra=None):
    brief = {
        "version": "synthetic-v1",
        "icp": "Synthetic organizations only",
        "offer": "Synthetic research review",
        "industry": "synthetic",
        "exclusions": [],
        "evidenceMaxAgeDays": None,
        "contactRequirement": "optional",
        **(extra or {}),
    }
    return {
        "schemaVersion": 1,
        "mode": "shadow",
        "workspaceId": workspace,
        "assignmentRevision": hashlib.sha256(
            json.dumps(brief, sort_keys=True).encode()
        ).hexdigest(),
        "brief": brief,
    }


def live_config(credential_file, *, enabled=True):
    config = json.loads(CONFIG_PATH.read_text())
    config["mode"] = "live"
    bot = copy.deepcopy(config["bots"][0])
    bot.update(
        tenant_id=WORKSPACE,
        managed_leads={"export": {"enabled": enabled, "credential_file": str(credential_file)}},
    )
    config["bots"] = [bot]
    return config


@pytest.fixture
def credential(tmp_path):
    tmp_path.chmod(0o700)
    path = tmp_path / "credential.json"
    path.write_text(
        json.dumps(
            {
                "baseUrl": BASE_URL,
                "workspaceId": WORKSPACE,
                "runnerId": RUNNER,
                "token": TOKEN,
            }
        )
    )
    path.chmod(0o600)
    return path


def connect(credential, monkeypatch, handler):
    original = httpx.Client

    def mocked(**kwargs):
        assert kwargs["follow_redirects"] is False
        assert kwargs["trust_env"] is False
        return original(**kwargs, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(httpx, "Client", mocked)
    return RunnerClient.from_file(credential, WORKSPACE)


def receipt_for(envelope, runner=RUNNER, workspace=WORKSPACE):
    payload_hash = hashlib.sha256(
        json.dumps(_normalized(envelope), sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    return {
        "schemaVersion": 1,
        "receiptId": str(
            uuid5(
                NAMESPACE_URL,
                json.dumps([workspace, "runner-shadow", runner, envelope["idempotencyKey"]]),
            )
        ),
        "mode": "shadow",
        "status": "shadow_received",
        "candidateCount": 1,
        "receivedAt": "2026-01-01T00:00:00Z",
        "assignmentRevision": envelope["assignmentRevision"],
        "payloadHash": payload_hash,
    }


def complete_reviewed(store, packet, status="research_next"):
    job = store.enqueue("healthcare", WORKSPACE, "entity-1", "public-research")
    lease = store.lease("worker")
    store.start(job["id"], lease["lease_token"])
    store.complete(job["id"], lease["lease_token"], {"packets": [packet]})
    store.set_packet_review(job["id"], 0, status)
    return job


def allow_egress(monkeypatch):
    async def allow(tool, server=None):
        assert (tool, server) == ("managed_leads.runner", "managed-leads.vercel.app")
        return EgressDecision(True, "test")

    monkeypatch.setattr("local_brain.command_center.bd_ml_export.authorize_egress", allow)


def test_default_roster_export_is_a_noop(tmp_path):
    store = BDConductor(tmp_path / "default.sqlite")
    service = BDService(store)
    job = store.enqueue("healthcare", "synthetic-healthcare", "entity", "research")
    lease = store.lease("worker")
    store.start(job["id"], lease["lease_token"])
    store.complete(job["id"], lease["lease_token"], {"packets": [sample_packet()]})
    store.set_packet_review(job["id"], 0, "research_next")
    assert asyncio.run(service.export_approved()) == []
    events = [event["kind"] for event in store.events()]
    assert "packet_exported" not in events
    assert "packet_export_failed" not in events
    packet = service.snapshot()["packets"][0]
    assert packet["export_status"] is None
    assert packet["review_status"] == "research_next"


def test_flag_unset_does_not_dial_even_when_bot_export_is_enabled(
    tmp_path, credential, monkeypatch
):
    calls = []
    monkeypatch.delenv("AIIA_MANAGED_LEADS_EXPORT_ENABLED", raising=False)
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: calls.append(kwargs) or (_ for _ in ()).throw(AssertionError("dialed")),
    )
    store = BDConductor(tmp_path / "flag-off.sqlite", config=live_config(credential))
    complete_reviewed(store, sample_packet())
    assert asyncio.run(BDService(store).export_approved()) == []
    assert calls == []
    assert store.snapshot()["jobs"][0].get("packet_exports") in (None, {})


def test_kill_switch_blocks_export_when_flag_is_on(tmp_path, credential, monkeypatch):
    monkeypatch.setenv("AIIA_MANAGED_LEADS_EXPORT_ENABLED", "1")
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(500)

    connect(credential, monkeypatch, handler)
    store = BDConductor(tmp_path / "killed.sqlite", config=live_config(credential))
    complete_reviewed(store, sample_packet())
    service = BDService(store)
    service.set_kill_switch(True)
    assert asyncio.run(service.export_approved()) == []
    assert calls == []


def test_only_research_next_is_exported(tmp_path, credential, monkeypatch):
    monkeypatch.setenv("AIIA_MANAGED_LEADS_EXPORT_ENABLED", "1")
    allow_egress(monkeypatch)
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(500)

    connect(credential, monkeypatch, handler)
    store = BDConductor(tmp_path / "status.sqlite", config=live_config(credential))
    for status in ("human_review_required", "watch", "dismissed"):
        job = store.enqueue("healthcare", WORKSPACE, status, "public-research")
        lease = store.lease("worker")
        store.start(job["id"], lease["lease_token"])
        store.complete(job["id"], lease["lease_token"], {"packets": [sample_packet()]})
        if status != "human_review_required":
            store.set_packet_review(job["id"], 0, status)
    assert asyncio.run(BDService(store).export_approved()) == []
    assert calls == []


def test_live_envelope_is_shadow_only_and_validates():
    assignment = assignment_body()
    job = {"id": "job-stable", "segment": "healthcare"}
    envelope = build_live_submission(assignment, job, 0, sample_packet(), tenant_id=WORKSPACE)
    normalized = _normalized(envelope)
    candidate = normalized["source"]["candidates"][0]
    assert envelope["mode"] == "shadow"
    assert candidate["identityStatus"] == "unknown"
    assert candidate["decision"] == "pending"
    assert candidate["contacts"] == []
    assert candidate["classification"] == "cold"
    assert candidate["routingTrail"]["mode"] == "live"
    assert candidate["claims"]
    confirmed = copy.deepcopy(envelope)
    confirmed["source"]["candidates"][0]["identityStatus"] = "confirmed"
    with pytest.raises(ValueError):
        _normalized(confirmed)
    contacted = copy.deepcopy(envelope)
    contacted["source"]["candidates"][0]["contacts"] = [
        {"candidateId": "x", "name": "Pat", "role": "buyer"}
    ]
    with pytest.raises(ValueError):
        _normalized(contacted)


def test_flag_on_exports_against_mocked_runner(tmp_path, credential, monkeypatch):
    monkeypatch.setenv("AIIA_MANAGED_LEADS_EXPORT_ENABLED", "1")
    allow_egress(monkeypatch)
    assignment = assignment_body()
    posts = []

    def handler(request):
        assert request.url.host == "managed-leads.vercel.app"
        assert request.headers["authorization"] == "Bearer " + TOKEN
        if request.url.path.endswith("/assignment"):
            return httpx.Response(200, json=assignment)
        envelope = json.loads(request.content)
        posts.append(envelope)
        receipt = receipt_for(envelope)
        return httpx.Response(201, json={"receipt": receipt, "replayed": False})

    connect(credential, monkeypatch, handler)
    store = BDConductor(tmp_path / "export.sqlite", config=live_config(credential))
    job = complete_reviewed(store, sample_packet())
    results = asyncio.run(BDService(store).export_approved())
    assert results[0]["status"] == "exported"
    assert results[0]["replayed"] is False
    restored = store.snapshot()["jobs"][0]
    assert restored["packet_exports"]["0"]["status"] == "exported"
    assert restored["packet_exports"]["0"]["receipt_id"] == results[0]["receipt_id"]
    events = store.events()
    assert events[-1]["kind"] == "packet_exported"
    blob = json.dumps(events) + json.dumps(BDService(store).snapshot())
    assert TOKEN not in blob
    public_packet = BDService(store).snapshot()["packets"][0]
    assert public_packet["export_status"] == "exported"
    assert public_packet["export_receipt_id"] == results[0]["receipt_id"]
    assert posts[0]["source"]["candidates"][0]["contacts"] == []
    assert posts[0]["source"]["candidates"][0]["routingTrail"]["mode"] == "live"
    assert asyncio.run(BDService(store).export_approved()) == []
    assert len(posts) == 1
    public = BDService(store)._packet(restored, sample_packet(), 0)
    assert public["job_id"] == job["id"]
    assert public["export_status"] == "exported"
    assert public["export_receipt_id"] == results[0]["receipt_id"]


def test_export_packet_disabled_without_bot_flag(tmp_path, credential):
    bot = {
        "tenant_id": WORKSPACE,
        "managed_leads": {"export": {"enabled": False, "credential_file": str(credential)}},
    }
    assert asyncio.run(export_packet(bot, {"id": "job"}, 0, sample_packet())) == {
        "status": "disabled"
    }


def test_idempotent_replay_keeps_the_same_receipt(tmp_path, credential, monkeypatch):
    monkeypatch.setenv("AIIA_MANAGED_LEADS_EXPORT_ENABLED", "1")
    allow_egress(monkeypatch)
    assignment = assignment_body()
    stored = {}

    def handler(request):
        if request.url.path.endswith("/assignment"):
            return httpx.Response(200, json=assignment)
        envelope = json.loads(request.content)
        receipt = receipt_for(envelope)
        key = envelope["idempotencyKey"]
        if key in stored:
            return httpx.Response(200, json={"receipt": stored[key], "replayed": True})
        stored[key] = receipt
        return httpx.Response(201, json={"receipt": receipt, "replayed": False})

    connect(credential, monkeypatch, handler)
    store = BDConductor(tmp_path / "replay.sqlite", config=live_config(credential))
    complete_reviewed(store, sample_packet())
    bot = store.bots["healthcare"]
    job = store.snapshot()["jobs"][0]
    first = asyncio.run(export_packet(bot, job, 0, sample_packet()))
    second = asyncio.run(export_packet(bot, job, 0, sample_packet()))
    assert first["status"] == second["status"] == "exported"
    assert first["receipt_id"] == second["receipt_id"]
    assert first["replayed"] is False and second["replayed"] is True


def test_assignment_change_fails_closed_then_refetches(tmp_path, credential, monkeypatch):
    monkeypatch.setenv("AIIA_MANAGED_LEADS_EXPORT_ENABLED", "1")
    allow_egress(monkeypatch)
    current = [assignment_body()]
    phase = {"post": 0}

    def handler(request):
        if request.url.path.endswith("/assignment"):
            return httpx.Response(200, json=current[0])
        phase["post"] += 1
        if phase["post"] == 1:
            return httpx.Response(409, text="assignment changed")
        envelope = json.loads(request.content)
        assert envelope["assignmentRevision"] == current[0]["assignmentRevision"]
        receipt = receipt_for(envelope)
        return httpx.Response(201, json={"receipt": receipt, "replayed": False})

    connect(credential, monkeypatch, handler)
    store = BDConductor(tmp_path / "revision.sqlite", config=live_config(credential))
    complete_reviewed(store, sample_packet())
    service = BDService(store)
    first = asyncio.run(service.export_approved())
    assert first[0]["status"] == "export_failed"
    current[0] = assignment_body(extra={"icp": "Updated synthetic organizations only"})
    second = asyncio.run(service.export_approved())
    assert second[0]["status"] == "exported"
    blob = json.dumps(store.events())
    assert TOKEN not in blob
    assert "Updated synthetic" not in blob


def test_wrong_runner_prefix_never_submits(tmp_path, monkeypatch):
    tmp_path.chmod(0o700)
    path = tmp_path / "credential.json"
    path.write_text(
        json.dumps(
            {
                "baseUrl": BASE_URL,
                "workspaceId": WORKSPACE,
                "runnerId": "not-studio",
                "token": TOKEN,
            }
        )
    )
    path.chmod(0o600)
    monkeypatch.setenv("AIIA_MANAGED_LEADS_EXPORT_ENABLED", "1")
    allow_egress(monkeypatch)
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(500)

    connect(path, monkeypatch, handler)
    bot = {
        "tenant_id": WORKSPACE,
        "managed_leads": {"export": {"enabled": True, "credential_file": str(path)}},
    }
    assert asyncio.run(export_packet(bot, {"id": "job"}, 0, sample_packet())) == {
        "status": "export_failed"
    }
    assert calls == []


def test_export_tick_cap_and_secrets_stay_out_of_events(tmp_path, credential, monkeypatch):
    monkeypatch.setenv("AIIA_MANAGED_LEADS_EXPORT_ENABLED", "1")
    allow_egress(monkeypatch)
    assignment = assignment_body()

    def handler(request):
        if request.url.path.endswith("/assignment"):
            return httpx.Response(200, json=assignment)
        envelope = json.loads(request.content)
        return httpx.Response(201, json={"receipt": receipt_for(envelope), "replayed": False})

    connect(credential, monkeypatch, handler)
    store = BDConductor(tmp_path / "cap.sqlite", config=live_config(credential))
    job = store.enqueue("healthcare", WORKSPACE, "many", "public-research")
    lease = store.lease("worker")
    store.start(job["id"], lease["lease_token"])
    store.complete(
        job["id"], lease["lease_token"], {"packets": [sample_packet() for _ in range(6)]}
    )
    for index in range(6):
        store.set_packet_review(job["id"], index, "research_next")
    first = asyncio.run(BDService(store).export_approved())
    assert len(first) == 5
    second = asyncio.run(BDService(store).export_approved())
    assert len(second) == 1
    dumped = json.dumps(store.events()) + json.dumps(BDService(store).snapshot())
    assert TOKEN not in dumped
    assert str(credential) not in dumped
