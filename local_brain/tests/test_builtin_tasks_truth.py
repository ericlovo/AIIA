"""Built-in tasks report what happened: a suite that never ran is a failure, not a quality signal."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from local_brain.command_center.aiia_tasks import (
    DAILY_BRIEF_MAX_TOKENS,
    DAILY_BRIEF_NUM_CTX,
    DAILY_BRIEF_RETRY_MAX_TOKENS,
    DAILY_BRIEF_RETRY_NUM_CTX,
    DAILY_BRIEF_TIMEOUT_SECONDS,
    TaskRunner,
    classify_monitor_services,
    daily_brief_ask_body,
    format_brief_platform_health,
    is_generation_timeout,
    parse_pytest_summary,
    partial_daily_brief,
)


def test_parse_pytest_summary_reads_the_summary_line_only():
    lines = [
        "ERROR local_brain/tests/test_phase2_config.py",
        "!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!",
        "91 warnings, 1 error in 1.71s",
    ]
    assert parse_pytest_summary(lines) == (0, 0, 1)
    assert parse_pytest_summary(["993 passed, 9 skipped, 6 warnings in 27.34s"]) == (993, 0, 0)
    assert parse_pytest_summary(["3 passed, 1 failed, 2 errors in 0.5s"]) == (3, 1, 2)
    assert parse_pytest_summary(["no summary here"]) == (0, 0, 0)


def test_every_builtin_task_is_listed_as_always_on_with_a_schedule():
    runner = TaskRunner(AsyncMock(), "/unused", None)
    rows = runner.get_all_tasks()
    assert rows
    for row in rows:
        assert row["enabled"] is True
        assert row["pausable"] is False
        assert row["schedule"].startswith(("every ", "daily "))
    brief = next(row for row in rows if row["task_id"] == "daily_brief")
    assert brief["schedule"] == "daily 07:00 America/Chicago"
    deploy = next(row for row in rows if row["task_id"] == "self_deploy")
    assert deploy["schedule"] == "every 15 min"


class _Proc:
    def __init__(self, output: bytes, returncode: int) -> None:
        self._output = output
        self.returncode = returncode
        self.killed = False

    async def communicate(self):
        return self._output, b""

    def kill(self):
        self.killed = True


def _runner(monkeypatch, output: bytes, returncode: int) -> TaskRunner:
    runner = TaskRunner(AsyncMock(), "/unused", None)
    calls: list[tuple] = []

    async def fake_exec(*args, **kwargs):
        calls.append(args)
        return _Proc(output, returncode)

    monkeypatch.setattr(
        "local_brain.command_center.aiia_tasks.asyncio.create_subprocess_exec", fake_exec
    )
    monkeypatch.setattr(
        "local_brain.command_center.aiia_tasks.os.walk",
        lambda root: iter([(str(root), [], ["test_a.py", "test_b.py"])]),
    )
    runner._aiia_request = AsyncMock(return_value={})  # type: ignore[method-assign]
    runner._emit_insight = AsyncMock()  # type: ignore[method-assign]
    runner._progress = AsyncMock()  # type: ignore[method-assign]
    runner._calls = calls  # type: ignore[attr-defined]
    return runner


def test_test_runner_raises_when_collection_is_interrupted(monkeypatch):
    output = b"ERROR local_brain/tests/test_phase2_config.py\n!!! Interrupted: 1 error during collection !!!\n1 error in 1.6s\n"
    runner = _runner(monkeypatch, output, returncode=2)
    with pytest.raises(RuntimeError, match="did not complete"):
        asyncio.run(runner._task_test_runner())
    args = runner._calls[0]  # type: ignore[attr-defined]
    # pytest is given the test root, not every file, so conftest governs collection.
    assert args[-1] == "local_brain/tests"
    assert not any(str(a).endswith("test_a.py") for a in args)
    runner._aiia_request.assert_not_called()  # type: ignore[attr-defined]


def test_test_runner_records_a_real_run(monkeypatch):
    runner = _runner(monkeypatch, b"...\n3 passed, 1 failed in 0.4s\n", returncode=1)
    with pytest.raises(RuntimeError, match="3 passed, 1 failed, 0 errors") as exc:
        asyncio.run(runner._task_test_runner())
    assert "3 passed" in exc.value.output
    assert runner._extra["test_trends"][-1]["passed"] == 3


def test_daily_brief_timeout_is_not_shorter_than_the_brain_ollama_timeout():
    assert DAILY_BRIEF_TIMEOUT_SECONDS >= 300
    assert DAILY_BRIEF_NUM_CTX < 32768
    assert DAILY_BRIEF_RETRY_NUM_CTX < DAILY_BRIEF_NUM_CTX
    assert DAILY_BRIEF_RETRY_MAX_TOKENS < DAILY_BRIEF_MAX_TOKENS


def test_daily_brief_ask_body_is_bounded_and_warms_up():
    first = daily_brief_ask_body("brief me")
    retry = daily_brief_ask_body("brief me", retry=True)
    assert first["think"] is False
    assert first["include_sessions"] is False
    assert first["n_results"] == 0
    assert first["warmup"] is True
    assert first["num_ctx"] == DAILY_BRIEF_NUM_CTX
    assert first["max_tokens"] == DAILY_BRIEF_MAX_TOKENS
    assert retry["warmup"] is False
    assert retry["num_ctx"] == DAILY_BRIEF_RETRY_NUM_CTX
    assert retry["max_tokens"] == DAILY_BRIEF_RETRY_MAX_TOKENS
    assert is_generation_timeout(RuntimeError('AIIA returned HTTP 504: {"detail":"timed out"}'))
    assert is_generation_timeout(
        RuntimeError(
            'AIIA returned HTTP 503: {"error":"local_model_timeout",'
            '"reason":"Local model generation timed out after 300s (model=qwen3:8b)"}'
        )
    )
    assert is_generation_timeout(httpx.ReadTimeout(""))
    assert not is_generation_timeout(RuntimeError("empty_answer"))
    assert not is_generation_timeout(
        RuntimeError('AIIA returned HTTP 503: {"error":"local_model_unavailable"}')
    )


def _brief_runner(monkeypatch, request_impl, services=None) -> TaskRunner:
    monitor = MagicMock()
    monitor.get_full_snapshot.return_value = {"services": services or {}}
    runner = TaskRunner(AsyncMock(), "/unused", monitor)
    runner._aiia_request = request_impl  # type: ignore[method-assign]
    runner._progress = AsyncMock()  # type: ignore[method-assign]
    runner._emit_insight = AsyncMock()  # type: ignore[method-assign]
    runner._run_git = AsyncMock(return_value="")  # type: ignore[method-assign]
    monkeypatch.setattr(
        "local_brain.command_center.aiia_tasks.generate_report", lambda **kwargs: {}
    )
    return runner


def test_daily_brief_sends_think_false_on_ask(monkeypatch):
    asked: list[dict] = []

    async def fake_request(method, path, body=None, timeout=30.0):
        if path == "/v1/aiia/ask":
            asked.append(body or {})
            return {"answer": "## 1. Shipped Code\nNothing notable."}
        return {"knowledge": {}, "memory": {}, "memories": [], "total_memories": 0}

    asyncio.run(_brief_runner(monkeypatch, fake_request)._task_daily_brief())
    assert asked
    assert asked[0]["think"] is False
    assert asked[0]["max_tokens"] == 1024
    assert asked[0]["include_sessions"] is False
    assert asked[0]["n_results"] == 0
    assert asked[0]["warmup"] is True
    assert asked[0]["num_ctx"] == DAILY_BRIEF_NUM_CTX


def test_daily_brief_retries_once_on_generation_timeout(monkeypatch):
    asked: list[dict] = []

    async def fake_request(method, path, body=None, timeout=30.0):
        if path == "/v1/aiia/ask":
            asked.append(dict(body or {}, timeout=timeout))
            if len(asked) == 1:
                raise RuntimeError(
                    'AIIA returned HTTP 504: {"detail":'
                    '"Local model generation timed out after 300s (model=qwen3:8b)"}'
                )
            return {"answer": "## 1. Shipped Code\nRetry wrote the brief."}
        return {"knowledge": {}, "memory": {}, "memories": [], "total_memories": 0}

    result = asyncio.run(_brief_runner(monkeypatch, fake_request)._task_daily_brief())
    assert len(asked) == 2
    assert asked[0]["warmup"] is True
    assert asked[0]["num_ctx"] == DAILY_BRIEF_NUM_CTX
    assert asked[1]["warmup"] is False
    assert asked[1]["num_ctx"] == DAILY_BRIEF_RETRY_NUM_CTX
    assert asked[1]["max_tokens"] == DAILY_BRIEF_RETRY_MAX_TOKENS
    assert asked[0]["timeout"] == DAILY_BRIEF_TIMEOUT_SECONDS
    assert "Retry wrote the brief" in result[1]


def test_daily_brief_writes_partial_brief_after_timeout_retry(monkeypatch):
    remembered: list[dict] = []
    asked: list[dict] = []

    async def fake_request(method, path, body=None, timeout=30.0):
        if path == "/v1/aiia/ask":
            asked.append(body or {})
            raise httpx.ReadTimeout("")
        if path == "/v1/aiia/remember":
            remembered.append(body or {})
        return {"total_docs": 1, "memories": [], "stats": {}, "total_memories": 0, "items": []}

    summary, brief = asyncio.run(_brief_runner(monkeypatch, fake_request)._task_daily_brief())
    assert len(asked) == 2
    assert "Partial brief (generation unavailable)" in summary
    assert "ReadTimeout" in brief
    assert "Generated narrative section was unavailable" in brief
    assert any("PARTIAL Daily Brief" in str(item.get("fact")) for item in remembered)


def test_daily_brief_does_not_retry_a_non_timeout_failure(monkeypatch):
    asked = []
    remembered: list[dict] = []

    async def fake_request(method, path, body=None, timeout=30.0):
        if path == "/v1/aiia/ask":
            asked.append(body or {})
            raise RuntimeError("empty_answer")
        if path == "/v1/aiia/remember":
            remembered.append(body or {})
        return {"knowledge": {}, "memory": {}, "memories": [], "total_memories": 0}

    summary, brief = asyncio.run(_brief_runner(monkeypatch, fake_request)._task_daily_brief())
    assert len(asked) == 1
    assert "Partial brief (generation unavailable)" in summary
    assert "empty_answer" in brief
    assert any("PARTIAL Daily Brief" in str(item.get("fact")) for item in remembered)


def test_test_runner_passes_clean_suite(monkeypatch):
    runner = _runner(monkeypatch, b"3 passed in 0.4s\n", returncode=0)
    assert asyncio.run(runner._task_test_runner())[0] == "3 passed, 0 failed, 0 errors"
    assert "asyncio" in runner._calls[0]


def test_test_runner_non_test_exit_is_failure_even_with_partial_results(monkeypatch):
    runner = _runner(monkeypatch, b"1 passed in 0.4s\ninternal error\n", returncode=3)
    with pytest.raises(RuntimeError, match="did not complete"):
        asyncio.run(runner._task_test_runner())


def test_failed_suite_updates_task_history_and_retains_report(monkeypatch):
    runner = _runner(monkeypatch, b"FAILED example\n3 passed, 1 failed in 0.4s\n", 1)
    runner.save_state = MagicMock()
    asyncio.run(runner._execute_task("test_runner"))
    task = runner.tasks["test_runner"]
    assert task["run_history"][0]["status"] == "failed"
    assert task["fail_count"] == 1
    assert "FAILED example" in task["last_output"]
    runner._aiia_request.assert_not_called()


def test_test_runner_uses_configured_test_interpreter(monkeypatch):
    monkeypatch.setenv("AIIA_TEST_PYTHON", "/isolated/tests/bin/python")
    runner = _runner(monkeypatch, b"3 passed in 0.4s\n", returncode=0)
    asyncio.run(runner._task_test_runner())
    assert runner._calls[0][0] == "/isolated/tests/bin/python"


def test_failed_brief_cannot_display_previous_success(monkeypatch):
    runner = _runner(monkeypatch, b"", 0)
    runner.save_state = MagicMock()
    runner.tasks["daily_brief"]["last_output"] = "Yesterday's successful brief"
    runner._implementations["daily_brief"] = AsyncMock(
        side_effect=RuntimeError("generation timeout")
    )
    asyncio.run(runner._execute_task("daily_brief"))
    assert runner.tasks["daily_brief"]["last_output"] is None
    assert runner.tasks["daily_brief"]["run_history"][0]["status"] == "failed"


_OPTIONAL_MONITOR = {
    "aiia": {
        "name": "AIIA Local Brain",
        "configured": True,
        "status": "online",
        "uptime_pct": 99.9,
        "avg_response_time_ms": 12,
    },
    "default": {
        "name": "App Analyst",
        "configured": False,
        "status": "not_configured",
    },
    "platform": {
        "name": "AIIA Platform",
        "configured": False,
        "status": "offline",
    },
    "ollama": {"name": "Ollama", "configured": True, "status": "offline"},
}


def test_classify_monitor_services_skips_not_configured_and_lists_real_failures():
    probed, skipped, failures = classify_monitor_services(_OPTIONAL_MONITOR)
    assert set(probed) == {"aiia", "ollama"}
    assert set(skipped) == {"default", "platform"}
    assert failures == ["Ollama"]
    block, listed = format_brief_platform_health(_OPTIONAL_MONITOR)
    assert listed == ["Ollama"]
    assert "App Analyst: not_configured" in block
    assert "AIIA Platform: not_configured" in block
    assert "do not recommend recovery" in block
    assert "Ollama: offline" in block
    assert "Real failures (configured services only): Ollama" in block
    assert "App Analyst: offline" not in block
    assert "AIIA Platform: offline" not in block


def test_daily_brief_prompt_skips_not_configured_and_only_lists_real_failures(monkeypatch):
    asked: list[dict] = []

    async def fake_request(method, path, body=None, timeout=30.0):
        if path == "/v1/aiia/ask":
            asked.append(body or {})
            return {"answer": "## 1. Shipped Code\nNothing notable."}
        return {"knowledge": {}, "memory": {}, "memories": [], "total_memories": 0}

    asyncio.run(
        _brief_runner(monkeypatch, fake_request, services=_OPTIONAL_MONITOR)._task_daily_brief()
    )
    prompt = asked[0]["question"]
    assert "Treat skipped / not_configured probes as absent" in prompt
    assert "Do not call them offline" in prompt
    assert "Do not tell anyone to recover them" in prompt
    assert "App Analyst: not_configured" in prompt
    assert "AIIA Platform: not_configured" in prompt
    assert "Ollama: offline" in prompt
    assert "Real failures (configured services only): Ollama" in prompt
    assert "App Analyst: offline" not in prompt
    assert "recover" in prompt.lower()


def test_partial_daily_brief_names_the_unavailable_section():
    text = partial_daily_brief(
        reason="HTTP 503: local_model_unavailable",
        commits_section="  No commits in last 24h",
        health_section="Configured services: none reporting\nReal failures (configured services only): none",
        token_section="  No token data available",
        wip_section="  No WIP items",
        priorities_section="  No priority data",
        kb_docs=10,
        kb_delta=1,
        total_memories=4,
        mem_delta=0,
        model="qwen3:8b",
    )
    assert "Unavailable — AIIA generation failed" in text
    assert "HTTP 503: local_model_unavailable" in text
    assert "partial brief from gathered evidence only" in text
