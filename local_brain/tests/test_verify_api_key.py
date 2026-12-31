"""Behavioral tests for Brain `verify_api_key`.

The decorator list is covered by test_brain_proxy_auth.py. These tests call
the gate itself so a config/key mismatch cannot silently become a 200.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from local_brain import local_api


@pytest.mark.asyncio
async def test_unset_config_allows_any_key(monkeypatch):
    monkeypatch.setattr(local_api, "_config", None)
    assert await local_api.verify_api_key(None) is None
    assert await local_api.verify_api_key("anything") is None


@pytest.mark.asyncio
async def test_empty_configured_key_is_open(monkeypatch):
    monkeypatch.setattr(local_api, "_config", SimpleNamespace(api_key=""))
    assert await local_api.verify_api_key(None) is None
    assert await local_api.verify_api_key("anything") is None


@pytest.mark.asyncio
async def test_configured_key_rejects_missing_and_wrong(monkeypatch):
    monkeypatch.setattr(local_api, "_config", SimpleNamespace(api_key="secret"))
    with pytest.raises(HTTPException) as missing:
        await local_api.verify_api_key(None)
    with pytest.raises(HTTPException) as wrong:
        await local_api.verify_api_key("nope")
    assert missing.value.status_code == wrong.value.status_code == 401
    assert missing.value.detail == "Invalid API key"
    assert await local_api.verify_api_key("secret") is None
