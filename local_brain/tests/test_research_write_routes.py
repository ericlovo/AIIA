"""HTTP tests for /v1/research write handlers (unauthenticated on Brain)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_brain.research import router as research


class _FakeStore:
    def __init__(self):
        self.created = []

    def create(self, **kwargs):
        self.created.append(kwargs)
        return SimpleNamespace(to_dict=lambda: {"id": "t1", **kwargs})

    def list_all(self):
        return []


@pytest.fixture
def research_client(monkeypatch):
    store = _FakeStore()
    monkeypatch.setattr(research, "_topic_store", store)
    monkeypatch.setattr(research, "_engine", None)
    app = FastAPI()
    app.include_router(research.router)
    return TestClient(app), store


def test_create_topic_requires_init(monkeypatch):
    monkeypatch.setattr(research, "_topic_store", None)
    app = FastAPI()
    app.include_router(research.router)
    response = TestClient(app).post("/v1/research/topics", json={"title": "t", "question": "q"})
    assert response.status_code == 503


def test_create_topic_rejects_unknown_profile(research_client):
    client, store = research_client
    response = client.post(
        "/v1/research/topics",
        json={"title": "t", "question": "q", "profile": "not-a-profile"},
    )
    assert response.status_code == 422
    assert store.created == []


def test_create_topic_persists_seeds(research_client):
    client, store = research_client
    response = client.post(
        "/v1/research/topics",
        json={
            "title": "Graph theory",
            "question": "What is known?",
            "seeds": ["https://example.com/paper"],
            "profile": "general",
        },
    )
    assert response.status_code == 201
    assert store.created == [
        {
            "title": "Graph theory",
            "question": "What is known?",
            "seeds": ["https://example.com/paper"],
            "profile": "general",
        }
    ]
    assert response.json()["id"] == "t1"


def test_run_requires_engine(research_client):
    client, _ = research_client
    response = client.post("/v1/research/topics/t1/run")
    assert response.status_code == 503
    assert "engine" in response.json()["detail"].lower()
