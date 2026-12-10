"""SafetyGate is the pre-execution check for AUTO / SUPERVISED / GATED actions.

These tests hit the gate directly. Command Center and ExecutionEngine both
call can_execute before spawn; a missing check here is a missing check there.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from local_brain.execution.executor import ExecutionEngine
from local_brain.execution.safety import SafetyGate, SafetyTier


def test_unknown_action_type_is_gated():
    gate = SafetyGate()
    assert gate.get_tier({"type": "made_up_action"}) is SafetyTier.GATED
    assert gate.get_tier({}) is SafetyTier.GATED


def test_lint_fix_is_auto_and_security_fix_is_gated():
    gate = SafetyGate()
    assert gate.get_tier({"type": "lint_fix"}) is SafetyTier.AUTO
    assert gate.get_tier({"type": "verify_lint"}) is SafetyTier.AUTO
    assert gate.get_tier({"type": "security_fix", "severity": "error"}) is SafetyTier.GATED
    assert gate.get_tier({"type": "security_fix", "severity": "critical"}) is SafetyTier.GATED
    assert gate.get_tier({"type": "commit"}) is SafetyTier.SUPERVISED


def test_kill_switch_blocks_everything():
    gate = SafetyGate()
    ok, _ = gate.can_execute({"type": "lint_fix", "files_affected": ["local_brain/cli.py"]})
    assert ok is True
    gate.kill_switch = True
    ok, reason = gate.can_execute({"type": "lint_fix", "files_affected": ["local_brain/cli.py"]})
    assert ok is False
    assert "kill switch" in reason


def test_forbidden_env_and_key_and_migration_paths():
    gate = SafetyGate()
    for path in (
        ".env",
        "dashboard/.env.local",
        "certs/prod.pem",
        "certs/prod.key",
        "local_brain/db/migration/001.sql",
        "render.yaml",
        "products/default-app/backend/main.py",
    ):
        ok, reason = gate.can_execute({"type": "lint_fix", "files_affected": [path]})
        assert ok is False, path
        assert "forbidden" in reason


def test_ordinary_source_file_is_allowed():
    gate = SafetyGate()
    ok, reason = gate.can_execute(
        {"type": "lint_fix", "files_affected": ["local_brain/execution/safety.py"]}
    )
    assert ok is True
    assert reason == ""


def test_file_count_cap():
    gate = SafetyGate(max_files_per_action=2)
    ok, reason = gate.can_execute({"type": "lint_fix", "files_affected": ["a.py", "b.py", "c.py"]})
    assert ok is False
    assert "3 files" in reason


def test_git_op_allowlist():
    gate = SafetyGate()
    assert gate.check_git_op("add") is True
    assert gate.check_git_op("commit") is True
    assert gate.check_git_op("PUSH") is False
    assert gate.check_git_op("reset") is False
    assert gate.check_git_op("rebase") is False


@pytest.mark.asyncio
async def test_execute_now_blocks_forbidden_paths_before_spawn(tmp_path):
    queue = MagicMock()
    queue.get_action.return_value = {
        "id": "act-1",
        "status": "approved",
        "type": "security_fix",
        "files_affected": [".env"],
    }
    config = MagicMock()
    config.execution_max_concurrent = 1
    config.execution_max_files_per_action = 20
    config.execution_data_dir = str(tmp_path)
    config.execution_branch_prefix = "aiia/"
    engine = ExecutionEngine(queue, config)
    result = await engine.execute_now("act-1")
    assert result["status"] == "blocked"
    assert "forbidden" in result["reason"]
    queue.set_executing.assert_not_called()
