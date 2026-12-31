"""HTTP tests for unauthenticated /v1/files write and search handlers."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_brain.indexer import router as idx


@pytest.fixture
def files_client(monkeypatch):
    monkeypatch.setattr(idx, "_index_running", False)
    monkeypatch.setattr(idx, "_last_result", {})
    monkeypatch.setattr(idx, "run_index", AsyncMock(return_value={"indexed": 3}))
    monkeypatch.setattr(idx, "search_files", AsyncMock(return_value=[{"path": "a.py"}]))
    app = FastAPI()
    app.include_router(idx.router)
    return TestClient(app)


def test_index_runs_and_records_result(files_client):
    started = files_client.post("/v1/files/index")
    assert started.status_code == 200
    assert started.json() == {"status": "started"}
    idx.run_index.assert_awaited_once()
    status = files_client.get("/v1/files/status")
    assert status.status_code == 200
    assert status.json()["last_result"] == {"indexed": 3}
    assert status.json()["running"] is False


def test_index_already_running_does_not_spawn(monkeypatch):
    monkeypatch.setattr(idx, "_index_running", True)
    monkeypatch.setattr(idx, "run_index", AsyncMock())
    app = FastAPI()
    app.include_router(idx.router)
    response = TestClient(app).post("/v1/files/index")
    assert response.json() == {"status": "already_running"}
    idx.run_index.assert_not_awaited()


def test_search_rejects_one_character_query(files_client):
    response = files_client.get("/v1/files/search", params={"q": "a"})
    assert response.status_code == 422
    idx.search_files.assert_not_awaited()


def test_search_caps_n_and_returns_hits(files_client):
    response = files_client.get("/v1/files/search", params={"q": "notes", "n": 99})
    assert response.status_code == 422  # n le=20
    ok = files_client.get("/v1/files/search", params={"q": "notes", "n": 8})
    assert ok.status_code == 200
    assert ok.json() == {"query": "notes", "results": [{"path": "a.py"}]}
    idx.search_files.assert_awaited_once_with("notes", n_results=8)
