"""Disabled health-tech vendor lane: isolation, private ICP, yield, offer-fit."""

import asyncio
import json
from datetime import datetime
from functools import wraps
from pathlib import Path
from zoneinfo import ZoneInfo

from local_brain.command_center import bd_pipeline as pipeline
from local_brain.command_center.bd_conductor import CONFIG_PATH, BDConductor
from local_brain.command_center.bd_icp import load_bot_profile, query_variants
from local_brain.command_center.bd_lanes import (
    SRG_HEALTHCARE,
    format_bd_yield_section,
    lane_option_label,
    lane_source_status,
    offer_fit_for,
    resolve_lane_label,
)
from local_brain.command_center.bd_service import BDService
from local_brain.command_center.daily_digest import collect_bd_yield
from local_brain.tests.test_bd_icp import (
    HEALTHCARE_THIRTY_THREE,
    SYNTHETIC_ICP,
    SYNTHETIC_SUPPRESSION,
    write_profile,
)

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_ICP = ROOT / "docs/examples/bd-icp/srg-healthcare.example.icp.json"
EXAMPLE_SUPPRESSION = ROOT / "docs/examples/bd-icp/srg-healthcare.example.suppression.json"


def async_test(fn):
    @wraps(fn)
    def run(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))

    return run


def test_roster_ships_disabled_srg_healthcare_lane():
    config = json.loads(CONFIG_PATH.read_text())
    bot = next(item for item in config["bots"] if item["id"] == "srg-healthcare")
    assert bot["enabled"] is False
    assert bot["schedule"]["enabled"] is False
    assert bot["segment"] == SRG_HEALTHCARE
    assert bot["tenant_id"] == "synthetic-srg-healthcare"
    assert bot["kind"] == "segment"
    healthcare = next(item for item in config["bots"] if item["id"] == "healthcare")
    assert healthcare["enabled"] is True
    assert healthcare["tenant_id"] == "synthetic-healthcare"
    assert healthcare["segment"] == "healthcare"


def test_lane_labels_stay_distinct_without_private_names():
    healthcare = resolve_lane_label(bot_id="healthcare", name="Healthcare research")
    vendor = resolve_lane_label(bot_id="srg-healthcare", name="Health-tech vendor research")
    assert healthcare == "Healthcare (healthcare)"
    assert vendor == "Healthcare (srg-healthcare)"
    assert healthcare != vendor
    assert "Smart" not in healthcare + vendor
    private = resolve_lane_label(
        bot_id="srg-healthcare",
        bot={"display_name": "Healthcare lane B"},
        icp={"display_name": "ignored-icp"},
    )
    assert private == "Healthcare lane B"
    from_icp = resolve_lane_label(
        bot_id="healthcare",
        icp={"label": "Healthcare lane A"},
    )
    assert from_icp == "Healthcare lane A"
    assert lane_option_label(vendor, enabled=False) == "Healthcare (srg-healthcare) · disabled"
    assert lane_option_label(healthcare, enabled=True) == "Healthcare (healthcare)"


def test_placeholder_example_ships_neutral_display_name():
    icp = json.loads(EXAMPLE_ICP.read_text(encoding="utf-8"))
    assert icp["display_name"] == "Healthcare (srg-healthcare)"
    assert "Smart" not in json.dumps(icp)


def test_snapshot_exposes_display_name_and_disabled_lane(tmp_path):
    config = json.loads(CONFIG_PATH.read_text())
    for bot in config["bots"]:
        if bot["id"] == "srg-healthcare":
            bot["display_name"] = "Healthcare lane B"
    service = BDService(BDConductor(tmp_path / "jobs.sqlite", config=config, clock=lambda: 1.0))
    snapshot = service.snapshot()
    by_id = {bot["id"]: bot for bot in snapshot["bots"]}
    assert by_id["healthcare"]["display_name"] == "Healthcare (healthcare)"
    assert by_id["srg-healthcare"]["display_name"] == "Healthcare lane B"
    assert by_id["srg-healthcare"]["enabled"] is False
    assert "leased" in by_id["healthcare"]["counts"]


def test_snapshot_uses_private_icp_display_name(tmp_path):
    folder = tmp_path / "private-srg"
    folder.mkdir()
    icp = json.loads(EXAMPLE_ICP.read_text(encoding="utf-8"))
    icp["display_name"] = "Healthcare lane B"
    (folder / "profile.icp.json").write_text(json.dumps(icp), encoding="utf-8")
    config = json.loads(CONFIG_PATH.read_text())
    for bot in config["bots"]:
        if bot["id"] == "srg-healthcare":
            bot["icp_dir"] = str(folder)
    service = BDService(BDConductor(tmp_path / "jobs.sqlite", config=config, clock=lambda: 1.0))
    snapshot = service.snapshot()
    by_id = {bot["id"]: bot for bot in snapshot["bots"]}
    assert by_id["srg-healthcare"]["display_name"] == "Healthcare lane B"
    assert by_id["healthcare"]["display_name"] == "Healthcare (healthcare)"


def test_srg_healthcare_query_rotates_default_families_without_icp():
    labels = [pipeline.discovery_plan(SRG_HEALTHCARE, rotation=index)[0] for index in range(5)]
    assert labels == [
        "funding-ehr",
        "hitrust-soc2",
        "new-cto",
        "integration-hiring",
        "cms-0057",
    ]
    query = pipeline.discovery_query(SRG_HEALTHCARE)
    assert "when:14d" in query
    assert "FHIR" in query or "EHR" in query


def test_placeholder_examples_load_as_this_lane_only(tmp_path):
    folder = tmp_path / "private-srg"
    folder.mkdir()
    icp = json.loads(EXAMPLE_ICP.read_text(encoding="utf-8"))
    suppression = json.loads(EXAMPLE_SUPPRESSION.read_text(encoding="utf-8"))
    (folder / "profile.icp.json").write_text(json.dumps(icp), encoding="utf-8")
    (folder / "profile.suppression.json").write_text(json.dumps(suppression), encoding="utf-8")
    bot = {"id": "srg-healthcare", "icp_dir": str(folder), "tenant_id": "synthetic-srg-healthcare"}
    profile = load_bot_profile(
        "srg-healthcare",
        bot=bot,
        tenant_id="synthetic-srg-healthcare",
        directory=tmp_path / "unused-root",
    )
    assert profile.status == "ok"
    assert profile.loaded is True
    assert profile.icp["display_name"] == "Healthcare (srg-healthcare)"
    assert (
        resolve_lane_label(
            bot_id="srg-healthcare",
            icp=profile.icp,
            name="Health-tech vendor research",
        )
        == "Healthcare (srg-healthcare)"
    )
    assert profile.customer == "Example Digital Health Studio"
    assert profile.suppression_count == 2
    assert "Northwind Wellness Apps LLC" in profile.organizations
    labels = [label for label, _ in query_variants(profile, SRG_HEALTHCARE)]
    assert labels[0] == "funding-ehr"
    assert "hitrust-soc2" in labels
    assert "Acme Widgets" not in profile.summary()


def test_private_path_does_not_read_healthcare_suppression(tmp_path, monkeypatch):
    shared = tmp_path / "shared-root"
    write_profile(
        shared,
        icp=SYNTHETIC_ICP,
        suppression=dict(SYNTHETIC_SUPPRESSION, organizations=HEALTHCARE_THIRTY_THREE),
    )
    monkeypatch.setenv("AIIA_BD_ICP_DIR", str(shared))
    private = tmp_path / "srg-private"
    icp = json.loads(EXAMPLE_ICP.read_text(encoding="utf-8"))
    suppression = json.loads(EXAMPLE_SUPPRESSION.read_text(encoding="utf-8"))
    private.mkdir()
    (private / "profile.icp.json").write_text(json.dumps(icp), encoding="utf-8")
    (private / "profile.suppression.json").write_text(json.dumps(suppression), encoding="utf-8")
    healthcare = load_bot_profile("healthcare", tenant_id="synthetic-healthcare")
    srg = load_bot_profile(
        "srg-healthcare",
        tenant_id="synthetic-srg-healthcare",
        bot={"icp_dir": str(private)},
    )
    assert healthcare.suppression_count == 33
    assert healthcare.customer == "Acme Widgets"
    assert srg.status == "ok"
    assert srg.suppression_count == 2
    assert healthcare.organizations[0] not in srg.organizations
    assert "Example Prospect 01" not in srg.organizations


def test_offer_fit_maps_trigger_to_named_offer():
    extraction = {
        "organization": "Synthetic Orchard Health Tech",
        "signal": "Series B to fund EHR and FHIR integrations",
        "quote": "The vendor will hire integration engineers for FHIR.",
    }
    fit = offer_fit_for(extraction, family_id="funding-ehr")
    assert fit["offer"]
    assert "EHR" in fit["offer"] or "FHIR" in fit["offer"] or "Workflow" in fit["offer"]
    assert fit["reason"]
    assert "Synthetic Orchard" not in (fit["reason"] or "")


def test_job_boards_and_funding_databases_are_data_unavailable():
    rows = {row["id"]: row for row in lane_source_status({"sources": ["google_news_rss"]})}
    assert rows["job_boards"]["status"] == "data_unavailable"
    assert rows["funding_databases"]["status"] == "data_unavailable"
    assert rows["google_news_rss"]["status"] == "data_unavailable"
    live = lane_source_status({"sources": ["google_news_rss"]}, news_enabled=True)
    assert {row["id"]: row for row in live}["google_news_rss"]["status"] == "available"


@async_test
async def test_srg_healthcare_replay_packet_includes_offer_fit(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("replay attempted network")

    import httpx

    monkeypatch.setattr(httpx, "AsyncClient", forbidden)
    result = await pipeline.run_pipeline(
        {
            "tenant_id": "synthetic-srg-healthcare",
            "segment": SRG_HEALTHCARE,
            "mode": "replay",
            "bot_id": "srg-healthcare",
        }
    )
    packet = result["packets"][0]
    assert packet["outreach_allowed"] is False
    assert packet["organization"] == "Synthetic Orchard Health Tech"
    assert packet["offer_fit"]["offer"]
    assert packet["offer_fit"]["reason"]


def test_snapshot_yield_is_per_lane(tmp_path):
    config = json.loads(CONFIG_PATH.read_text())
    now = datetime(2026, 10, 27, 10, tzinfo=ZoneInfo("America/Chicago")).timestamp()
    store = BDConductor(tmp_path / "jobs.sqlite", config=config, clock=lambda: now)
    service = BDService(store)

    async def pipeline_for(job, emit):
        return {"packets": [], "research_outcome": "supported"}

    service.pipeline = pipeline_for
    store.enqueue("healthcare", "synthetic-healthcare", "one", "research")
    asyncio.run(service.run_once())

    store.config["max_attempts"] = 1
    failed = store.enqueue("pe-diligence", "synthetic-pe", "two", "research")
    leased = store.lease("worker")
    store.start(failed["id"], leased["lease_token"])
    store.fail(failed["id"], leased["lease_token"], "provider_failed")

    accepted = store.enqueue("alumni-associations", "synthetic-alumni", "three", "research")
    leased = store.lease("worker")
    store.start(accepted["id"], leased["lease_token"])
    store.complete(
        accepted["id"],
        leased["lease_token"],
        {
            "packets": [
                {
                    "organization": "Synthetic Orchard Alumni Association",
                    "disposition": "research",
                    "source_url": "https://example.org/alumni",
                    "signals": ["membership platform"],
                    "insights": [],
                }
            ],
            "research_outcome": "inconclusive",
        },
    )
    store.set_packet_review(accepted["id"], 0, "research_next")

    snapshot = service.snapshot()
    lanes = snapshot["daily_summary"]["lanes"]
    assert lanes["healthcare"]["proposed"] == 1
    assert lanes["pe-diligence"]["failed"] == 1
    assert lanes["alumni-associations"]["accepted"] == 1
    assert lanes["srg-healthcare"] == {
        "proposed": 0,
        "inconclusive": 0,
        "rejected": 0,
        "failed": 0,
        "accepted": 0,
        "enabled": False,
    }
    healthcare = next(bot for bot in snapshot["bots"] if bot["id"] == "healthcare")
    srg_lane = next(bot for bot in snapshot["bots"] if bot["id"] == "srg-healthcare")
    assert healthcare["yield_today"]["proposed"] == 1
    assert srg_lane["yield_today"]["proposed"] == 0
    assert srg_lane["enabled"] is False
    section = format_bd_yield_section(lanes)
    assert section[0] == "BD research"
    assert any(line.startswith("- healthcare ·") and "1 proposed" in line for line in section)
    assert any("srg-healthcare · disabled" in line for line in section)


def test_collect_bd_yield_missing_database_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv("AIIA_BD_DATABASE", str(tmp_path / "missing.sqlite3"))
    assert collect_bd_yield() == "data_unavailable"


def test_disabled_lane_is_not_shadow_queued(tmp_path):
    config = json.loads(CONFIG_PATH.read_text())
    store = BDConductor(tmp_path / "jobs.sqlite", config=config, clock=lambda: 1_800_000_000.0)
    service = BDService(store)
    queued = service.enqueue_cycle(shadow=True)
    jobs = store.snapshot()["jobs"]
    assert len(queued) == 4
    assert all(job["bot_id"] != "srg-healthcare" for job in jobs)
