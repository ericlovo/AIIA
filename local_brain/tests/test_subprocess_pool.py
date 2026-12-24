"""SubprocessPool is the spawn path for the execution engine.

These tests hit the pool directly with python -c. Git ref checks and ruff
argv shaping are covered on other branches; this covers timeout, kill, cwd,
and that the command is not passed through a shell.
"""

from __future__ import annotations

import asyncio
import sys

import pytest

from local_brain.execution.subprocess_pool import (
    ExecutionTimeout,
    SubprocessPool,
    SubprocessResult,
)


@pytest.mark.asyncio
async def test_run_captures_stdout(tmp_path):
    pool = SubprocessPool(max_concurrent=1)
    result = await pool.run(
        [sys.executable, "-c", "print('pool-ok')"],
        cwd=str(tmp_path),
        timeout=10,
    )
    assert result.returncode == 0
    assert "pool-ok" in result.stdout
    assert result.timed_out is False
    assert pool.active_count == 0


@pytest.mark.asyncio
async def test_cwd_is_the_child_working_directory(tmp_path):
    marker = tmp_path / "here.txt"
    pool = SubprocessPool()
    result = await pool.run(
        [sys.executable, "-c", "open('here.txt', 'w').write('ok')"],
        cwd=str(tmp_path),
        timeout=10,
    )
    assert result.returncode == 0
    assert marker.read_text() == "ok"


@pytest.mark.asyncio
async def test_timeout_kills_the_child(tmp_path):
    pool = SubprocessPool()
    with pytest.raises(ExecutionTimeout, match="timed out"):
        await pool.run(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            cwd=str(tmp_path),
            timeout=0.4,
        )
    assert pool.active_count == 0


@pytest.mark.asyncio
async def test_command_is_not_passed_through_a_shell(tmp_path):
    pool = SubprocessPool()
    with pytest.raises(FileNotFoundError):
        await pool.run(
            ["python3 -c 'print(1)'"],
            cwd=str(tmp_path),
            timeout=5,
        )


@pytest.mark.asyncio
async def test_kill_all_unblocks_a_running_child(tmp_path):
    pool = SubprocessPool()
    task = asyncio.create_task(
        pool.run(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            cwd=str(tmp_path),
            timeout=20,
        )
    )
    for _ in range(50):
        if pool.active_count:
            break
        await asyncio.sleep(0.02)
    assert pool.active_count == 1
    killed = await pool.kill_all()
    assert killed >= 1
    result = await asyncio.wait_for(task, timeout=5)
    assert result.returncode != 0
    assert pool.active_count == 0


@pytest.mark.asyncio
async def test_run_claude_code_keeps_the_prompt_as_one_argument(tmp_path):
    pool = SubprocessPool()
    captured: list[list[str]] = []

    async def fake_run(cmd, cwd, timeout):
        captured.append(list(cmd))
        return SubprocessResult(returncode=0, stdout="", stderr="", duration_ms=1)

    pool.run = fake_run  # type: ignore[method-assign]
    prompt = "do --help; rm -rf /"
    await pool.run_claude_code(prompt, cwd=str(tmp_path), timeout=5)
    assert captured == [["claude", "--print", "--dangerously-skip-permissions", prompt]]
    assert captured[0][3] == prompt
