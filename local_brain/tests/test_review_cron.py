import asyncio
import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import pytest

from local_brain.command_center import aiia_tasks
from local_brain.command_center import review_cron as cron


@pytest.fixture()
def install(monkeypatch, tmp_path):
    monkeypatch.setattr(cron, "ROOT", tmp_path)
    tmp_path.chmod(0o700)
    for filename, value in {
        "enabled.json": json.dumps({key: key.title() for key in cron.SLOTS}),
        "run.py": "",
    }.items():
        path = tmp_path / filename
        path.write_text(value)
        path.chmod(0o600)
    return tmp_path


def test_opt_in_and_permissions(install):
    assert len(cron.definitions()) == 4
    manifest = install / "enabled.json"
    manifest.chmod(0o640)
    assert not cron.definitions()
    manifest.unlink()
    assert not cron.definitions()
    manifest.symlink_to(install / "run.py")
    assert not cron.definitions()


def test_cron_only_and_dst(monkeypatch, install):
    rows = cron.definitions()
    monkeypatch.setattr(aiia_tasks, "TASK_DEFINITIONS", rows)
    runner = aiia_tasks.TaskRunner(AsyncMock(), "/unused", None)
    for name in cron.TASKS:
        assert "error" in asyncio.run(runner.trigger_task(name))
    for month, offset in [(1, 6), (7, 5)]:
        for key, lane in cron.TASKS.items():
            hour, minute = cron.SLOTS[lane]
            now = datetime(2026, month, 3, hour + offset, minute, tzinfo=timezone.utc)
            monkeypatch.setattr(aiia_tasks, "_utc_now", lambda now=now: now)
            assert runner._find_due_task() == key
            runner.tasks[key]["last_run"] = now.isoformat()
        assert runner._find_due_task() is None


@pytest.mark.parametrize(
    "raw",
    [b"secret", b'{"step":"secret"}', b'{"status":"verified","available":true,"added":0,"held":0}'],
)
def test_fail_closed(raw):
    with pytest.raises(RuntimeError, match="^Review receipt unavailable$"):
        cron.summarize(raw, 0)


def test_sanitized_runner(install, monkeypatch):
    child = Mock(returncode=0)
    child.communicate = AsyncMock(
        return_value=(
            b'{"status":"verified","available":2,"added":1,"held":0,"extra":"sensitive"}',
            None,
        )
    )
    spawn = AsyncMock(return_value=child)
    monkeypatch.setenv("EXAMPLE_PRIVATE_KEY", "secret")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    assert (
        asyncio.run(cron.run("review_imaging"))
        == "2 for review, 1 added, 0 checks held. Manual outreach."
    )
    assert "EXAMPLE_PRIVATE_KEY" not in spawn.call_args.kwargs["env"]
    assert spawn.call_args.args[-1] == "imaging"
    assert spawn.call_args.kwargs["start_new_session"]
    assert spawn.call_args.kwargs["stderr"] == asyncio.subprocess.DEVNULL
    (install / "run.py").chmod(0o644)
    with pytest.raises(RuntimeError, match="Unsafe"):
        asyncio.run(cron.run("review_imaging"))
    spawn.assert_awaited_once()


def test_no_work_after_timeout(install, monkeypatch):
    child = Mock(pid=120, wait=AsyncMock(), communicate=AsyncMock(side_effect=asyncio.TimeoutError))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=child))
    kill = Mock()
    monkeypatch.setattr(cron.os, "killpg", kill)
    with pytest.raises(RuntimeError, match="time limit"):
        asyncio.run(cron.run("review_education"))
    kill.assert_called_once_with(child.pid, cron.signal.SIGKILL)
    child.wait.assert_awaited_once()
