"""HTTP tests for POST /v1/voice/transcribe."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_brain.voice.router import router


@pytest.fixture
def transcribe_env(monkeypatch):
    seen: dict = {}

    def fake_transcribe(data, filename="audio.webm"):
        seen["filename"] = filename
        seen["data"] = data
        return {"text": "hello", "language": "en", "duration": 1.0}

    monkeypatch.setattr("local_brain.voice.router.transcribe_bytes", fake_transcribe)
    app = FastAPI()
    app.include_router(router)
    return TestClient(app), seen


def test_transcribe_sanitizes_filename(transcribe_env):
    client, seen = transcribe_env
    response = client.post(
        "/v1/voice/transcribe",
        files={"file": ("../../tmp/x.webm", b"abc", "audio/webm")},
    )
    assert response.status_code == 200
    assert response.json()["text"] == "hello"
    assert seen["filename"] == "x.webm"
    assert seen["data"] == b"abc"


def test_transcribe_rejects_empty(transcribe_env):
    client, seen = transcribe_env
    response = client.post(
        "/v1/voice/transcribe",
        files={"file": ("note.webm", b"", "audio/webm")},
    )
    assert response.status_code == 400
    assert seen == {}


def test_transcribe_maps_model_error_to_503(transcribe_env, monkeypatch):
    client, _ = transcribe_env

    def missing(_data, filename="audio.webm"):
        return {"text": "", "error": "faster-whisper not installed"}

    monkeypatch.setattr("local_brain.voice.router.transcribe_bytes", missing)
    response = client.post(
        "/v1/voice/transcribe",
        files={"file": ("note.webm", b"abc", "audio/webm")},
    )
    assert response.status_code == 503
