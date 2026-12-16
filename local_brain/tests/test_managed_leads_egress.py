"""The account adapter gets one explicit host exception, never general web egress."""

import asyncio
from types import SimpleNamespace

import pytest

from local_brain import egress


@pytest.fixture(autouse=True)
def isolated_egress(monkeypatch):
    monkeypatch.delenv("AIIA_MANAGED_LEADS_READ_ENABLED", raising=False)
    monkeypatch.setattr(egress, "get_config", lambda: SimpleNamespace(airgap_enabled=True))
    monkeypatch.setattr(egress, "report_denied_bg", lambda *args: None)
    monkeypatch.setattr(egress, "_client", lambda: None)


@pytest.fixture(params=["sync", "async"])
def authorize(request):
    if request.param == "sync":
        return egress.authorize_egress_sync
    return lambda tool, server=None: asyncio.run(egress.authorize_egress(tool, server))


@pytest.mark.parametrize("flag", [None, "", "0", "true", "TRUE", " 1"])
def test_read_requires_exact_opt_in(monkeypatch, authorize, flag):
    if flag is not None:
        monkeypatch.setenv("AIIA_MANAGED_LEADS_READ_ENABLED", flag)
    assert not authorize("managed_leads.read", "managed-leads.vercel.app").allowed


def test_enabled_read_at_exact_host_only(monkeypatch, authorize):
    monkeypatch.setenv("AIIA_MANAGED_LEADS_READ_ENABLED", "1")
    assert authorize("managed_leads.read", "managed-leads.vercel.app").allowed
    assert not authorize("web.fetch", "managed-leads.vercel.app").allowed
    assert not authorize("managed_leads.write", "managed-leads.vercel.app").allowed


@pytest.mark.parametrize(
    "host",
    [
        None,
        "",
        "example.org",
        "https://managed-leads.vercel.app",
        "managed-leads.vercel.app.evil.org",
        "managed-leads.vercel.app:443",
        "MANAGED-LEADS.VERCEL.APP",
        "managed-leads.vercel.app/",
    ],
)
@pytest.mark.parametrize("airgap", [True, False])
def test_wrong_host_denied_even_when_enabled(monkeypatch, authorize, host, airgap):
    monkeypatch.setenv("AIIA_MANAGED_LEADS_READ_ENABLED", "1")
    monkeypatch.setattr(egress, "get_config", lambda: SimpleNamespace(airgap_enabled=airgap))
    assert not authorize("managed_leads.read", host).allowed


def test_disabled_read_stays_disabled_outside_airgap(monkeypatch, authorize):
    monkeypatch.setattr(egress, "get_config", lambda: SimpleNamespace(airgap_enabled=False))
    assert not authorize("managed_leads.read", "managed-leads.vercel.app").allowed


def test_health_reports_only_specific_exception(monkeypatch):
    assert egress.airgap_status()["egress"]["managed_leads.read"] == "disabled"
    monkeypatch.setenv("AIIA_MANAGED_LEADS_READ_ENABLED", "1")
    status = egress.airgap_status()
    assert status["enabled"] is True
    assert status["egress"]["managed_leads.read"] == "airgap-allowlisted"
    assert status["egress"]["web.fetch"] == "disabled"
