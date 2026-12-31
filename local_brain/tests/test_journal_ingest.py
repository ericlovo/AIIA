"""HTTP tests for POST /v1/journal/ingest (vault write path)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_brain.journal.router import router


def _result(**overrides):
    payload = dict(
        vault_path=Path("/tmp/inbox/session.md"),
        vault_relative="00-Inbox/session.md",
        distilled=True,
        transcription_model="whisper-large-v3-turbo",
        transcript="hello",
        distillation_provider="anthropic",
        distillation_model="claude",
        markdown="# hello",
    )
    payload.update(overrides)
    return SimpleNamespace(**payload)


@pytest.fixture
def ingest_env(monkeypatch):
    seen: dict = {}

    async def fake_process(session):
        seen["session"] = session
        return _result()

    monkeypatch.setattr("local_brain.journal.router.process_session", fake_process)
    app = FastAPI()
    app.include_router(router)
    return TestClient(app), seen


def test_ingest_writes_sanitized_filename(ingest_env):
    client, seen = ingest_env
    response = client.post(
        "/v1/journal/ingest",
        files={"audio": ("../../etc/passwd.m4a", b"abc123", "audio/mp4")},
        data={"language": "en", "duration_seconds": "12"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["vault_relative"] == "00-Inbox/session.md"
    assert body["transcription"]["text"] == "hello"
    session = seen["session"]
    assert session.source_filename == "passwd.m4a"
    assert session.language == "en"
    assert session.duration_seconds == 12
    assert session.audio_bytes == b"abc123"


def test_ingest_rejects_empty_audio(ingest_env):
    client, seen = ingest_env
    response = client.post(
        "/v1/journal/ingest",
        files={"audio": ("note.m4a", b"", "audio/mp4")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"]
    assert seen == {}


def test_ingest_rejects_invalid_started_at(ingest_env):
    client, seen = ingest_env
    response = client.post(
        "/v1/journal/ingest",
        files={"audio": ("note.m4a", b"abc", "audio/mp4")},
        data={"started_at": "not-a-date"},
    )
    assert response.status_code == 400
    assert "ISO-8601" in response.json()["detail"]
    assert seen == {}


def test_ingest_rejects_non_iso_language(ingest_env):
    client, seen = ingest_env
    response = client.post(
        "/v1/journal/ingest",
        files={"audio": ("note.m4a", b"abc", "audio/mp4")},
        data={"language": "en; rm -rf /"},
    )
    assert response.status_code == 400
    assert "ISO-639" in response.json()["detail"]
    assert seen == {}


def test_ingest_caps_duration_at_one_day(ingest_env):
    client, seen = ingest_env
    response = client.post(
        "/v1/journal/ingest",
        files={"audio": ("note.m4a", b"abc", "audio/mp4")},
        data={"duration_seconds": "999999"},
    )
    assert response.status_code == 200
    assert seen["session"].duration_seconds == 86_400
