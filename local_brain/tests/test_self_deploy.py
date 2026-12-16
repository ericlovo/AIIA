"""Opt-in Mini self-deploy: ff-only, refuse dirty/local commits, BD gap, rollback, dry-run."""

from __future__ import annotations

import os
import subprocess
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest

from local_brain.command_center import self_deploy
from local_brain.command_center.aiia_tasks import TASK_DEFINITIONS, TaskRunner
from local_brain.command_center.self_deploy import (
    SELF_DEPLOY_DRY_RUN_ENV,
    SELF_DEPLOY_ENV,
    Attempt,
    DeployHooks,
    GitState,
    bd_slot_gap,
    format_attempt_line,
    inspect_git,
    refuse_reason,
    run_cycle,
    run_git,
    snapshot_has_active_job,
    verify_stack,
)

CHI = ZoneInfo("America/Chicago")


def _runner(repo_path: str | Path) -> TaskRunner:
    runner = TaskRunner(AsyncMock(), str(repo_path), None)
    runner._progress = AsyncMock()
    runner._emit_insight = AsyncMock()
    return runner


def _git(path: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), *args],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    return result.stdout.strip()


def _configure_git(repo: Path) -> None:
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "commit.gpgsign", "false")
    _git(repo, "config", "pull.ff", "only")


def _commit_file(repo: Path, name: str, content: str, message: str) -> str:
    dest = repo / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content)
    _git(repo, "add", name)
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _linked_repos(tmp_path: Path) -> tuple[Path, Path, Path, str]:
    origin = tmp_path / "origin.git"
    origin.mkdir()
    _git(origin, "init", "--bare", "-b", "main")
    seed = tmp_path / "seed"
    seed.mkdir()
    _git(seed, "init", "-b", "main")
    _configure_git(seed)
    sha = _commit_file(seed, "README.md", "# AIIA\n", "initial")
    _git(seed, "remote", "add", "origin", str(origin))
    _git(seed, "push", "-u", "origin", "main")
    checkout = tmp_path / "checkout"
    subprocess.run(
        ["git", "clone", str(origin), str(checkout)],
        check=True,
        capture_output=True,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    _configure_git(checkout)
    return checkout, origin, seed, sha


def _ok_http(url: str) -> tuple[int, object]:
    if url.endswith("/health") and "/api/" not in url:
        return 200, {"status": "online"}
    if url.endswith("/api/health"):
        return 200, {}
    if url.endswith("/api/bd/snapshot"):
        return 200, {
            "timestamp": 1,
            "jobs": [],
            "bots": [],
            "job_counts": {"running": 0, "leased": 0},
        }
    raise AssertionError(url)


def _fail_health(url: str) -> tuple[int, object]:
    if url.endswith("/health") and "/api/" not in url:
        return 503, {"status": "offline"}
    if url.endswith("/api/health"):
        return 200, {}
    if url.endswith("/api/bd/snapshot"):
        return 200, {"timestamp": 1, "jobs": [], "bots": []}
    raise AssertionError(url)


def _chi(hour: int, minute: int, day: int = 8) -> datetime:
    """Tuesday 8 Dec 2026 unless `day` is set. America/Chicago wall clock."""
    return datetime(2026, 12, day, hour, minute, tzinfo=CHI)


def _hooks(**kwargs) -> DeployHooks:
    defaults = dict(
        http_get=_ok_http,
        restart=lambda: None,
        sleep=lambda _delay: None,
        now=lambda: _chi(10, 12),
        verify_attempts=1,
        verify_pause=0,
        install_python=lambda _repo: None,
        install_node=lambda _repo, _d: None,
    )
    defaults.update(kwargs)
    return DeployHooks(**defaults)


def test_self_deploy_is_off_by_default_and_not_a_silent_pull():
    assert self_deploy.self_deploy_enabled({}) is False
    assert self_deploy.self_deploy_enabled({SELF_DEPLOY_ENV: "1"}) is True
    assert self_deploy.self_deploy_enabled({SELF_DEPLOY_ENV: "true"}) is False
    defn = TASK_DEFINITIONS["self_deploy"]
    assert "AIIA_SELF_DEPLOY=1" in defn["description"]
    assert defn["schedule_seconds"] == 900


def test_run_git_refuses_push_and_force():
    with pytest.raises(RuntimeError, match="refused"):
        run_git(".", "push", "origin", "main")
    with pytest.raises(RuntimeError, match="refused"):
        run_git(".", "fetch", "--force", "origin")
    with pytest.raises(RuntimeError, match="refused"):
        run_git(".", "rebase", "origin/main")


def test_refuse_reason_on_local_commits_and_dirty_tree():
    dirty = GitState("a" * 40, "b" * 40, "main", " M README.md", 0, 1)
    assert refuse_reason(dirty) == "uncommitted tracked changes"
    local = GitState("a" * 40, "b" * 40, "main", "", 2, 1)
    assert refuse_reason(local) == "local commits ahead of origin/main"
    branch = GitState("a" * 40, "b" * 40, "feature", "", 0, 1)
    assert "not on main" in (refuse_reason(branch) or "")
    clean = GitState("a" * 40, "b" * 40, "main", "", 0, 1)
    assert refuse_reason(clean) is None


def test_waiting_for_a_slot_gap():
    idle = {"jobs": [], "job_counts": {"running": 0, "leased": 0}}
    running = {
        "jobs": [{"state": "running"}],
        "job_counts": {"running": 1, "leased": 0},
        "status_banner": {"state": "running"},
    }
    assert snapshot_has_active_job(running) is True
    assert snapshot_has_active_job(idle) is False

    gap = bd_slot_gap(_chi(10, 12), idle)
    assert gap.ok is True
    assert "gap" in gap.reason

    at_slot = bd_slot_gap(_chi(10, 0), idle)
    assert at_slot.ok is False
    assert "waiting" in at_slot.reason

    near_next = bd_slot_gap(_chi(10, 29), idle)
    assert near_next.ok is False

    busy = bd_slot_gap(_chi(10, 12), running)
    assert busy.ok is False
    assert "running" in busy.reason

    evening = bd_slot_gap(_chi(19, 0), idle)
    assert evening.ok is True
    assert "outside" in evening.reason

    weekend = bd_slot_gap(_chi(10, 12, day=12), idle)
    assert weekend.ok is True

    missing = bd_slot_gap(_chi(10, 12), None, snapshot_error="connection refused")
    assert missing.ok is False


@pytest.mark.asyncio
async def test_disabled_task_does_not_fetch_or_pull(tmp_path, monkeypatch):
    monkeypatch.delenv(SELF_DEPLOY_ENV, raising=False)
    checkout, *_rest = _linked_repos(tmp_path)
    runner = _runner(checkout)
    summary = await runner._task_self_deploy()
    assert "disabled" in summary
    assert _git(checkout, "rev-parse", "HEAD") == _git(checkout, "rev-parse", "origin/main")


def test_fast_forward_only_deploys_and_records_sha(tmp_path, monkeypatch):
    monkeypatch.setenv(SELF_DEPLOY_ENV, "1")
    monkeypatch.delenv(SELF_DEPLOY_DRY_RUN_ENV, raising=False)
    checkout, _origin, seed, sha = _linked_repos(tmp_path)
    ahead = _commit_file(seed, "docs.md", "# docs\n", "origin ahead")
    _git(seed, "push", "origin", "main")
    log = tmp_path / "attempts.jsonl"
    restarts: list[str] = []
    result = run_cycle(
        checkout,
        log_path=log,
        hooks=_hooks(restart=lambda: restarts.append("kick")),
        environ={SELF_DEPLOY_ENV: "1"},
    )
    assert _git(checkout, "rev-parse", "HEAD") == ahead
    assert sha != ahead
    assert result.attempt and result.attempt.status == "deployed"
    assert result.attempt.sha == ahead
    assert "deployed" in result.summary
    assert ahead[:8] in result.summary
    assert restarts == ["kick"]


def test_refuses_dirty_tracked_tree(tmp_path, monkeypatch):
    monkeypatch.setenv(SELF_DEPLOY_ENV, "1")
    checkout, _origin, seed, sha = _linked_repos(tmp_path)
    _commit_file(seed, "docs.md", "# docs\n", "origin ahead")
    _git(seed, "push", "origin", "main")
    (checkout / "README.md").write_text("# dirty\n")
    log = tmp_path / "attempts.jsonl"
    result = run_cycle(
        checkout,
        log_path=log,
        hooks=_hooks(),
        environ={SELF_DEPLOY_ENV: "1"},
    )
    assert result.attempt and result.attempt.status == "blocked"
    assert "tracked changes" in (result.attempt.reason)
    assert _git(checkout, "rev-parse", "HEAD") == sha
    assert "blocked" in result.summary


def test_refuses_local_commits(tmp_path, monkeypatch):
    monkeypatch.setenv(SELF_DEPLOY_ENV, "1")
    checkout, _origin, seed, sha = _linked_repos(tmp_path)
    _commit_file(seed, "docs.md", "# docs\n", "origin ahead")
    _git(seed, "push", "origin", "main")
    local = _commit_file(checkout, "local.md", "# local\n", "local only")
    log = tmp_path / "attempts.jsonl"
    result = run_cycle(
        checkout,
        log_path=log,
        hooks=_hooks(),
        environ={SELF_DEPLOY_ENV: "1"},
    )
    assert result.attempt and result.attempt.status == "blocked"
    assert "local commits" in result.attempt.reason
    assert _git(checkout, "rev-parse", "HEAD") == local
    assert "docs.md" not in _git(checkout, "ls-tree", "-r", "--name-only", "HEAD")
    assert sha != local


def test_waits_for_slot_gap_without_moving_head(tmp_path):
    checkout, _origin, seed, sha = _linked_repos(tmp_path)
    _commit_file(seed, "docs.md", "# docs\n", "origin ahead")
    _git(seed, "push", "origin", "main")
    log = tmp_path / "attempts.jsonl"
    result = run_cycle(
        checkout,
        log_path=log,
        hooks=_hooks(now=lambda: _chi(10, 0)),
        environ={SELF_DEPLOY_ENV: "1"},
    )
    assert result.deferred is True
    assert "waiting" in result.summary
    assert _git(checkout, "rev-parse", "HEAD") == sha
    assert not log.exists() or "blocked" not in log.read_text()


def test_rollback_on_failed_health_check(tmp_path):
    checkout, _origin, seed, sha = _linked_repos(tmp_path)
    ahead = _commit_file(seed, "docs.md", "# docs\n", "origin ahead")
    _git(seed, "push", "origin", "main")
    log = tmp_path / "attempts.jsonl"
    restarts: list[str] = []
    result = run_cycle(
        checkout,
        log_path=log,
        hooks=_hooks(http_get=_fail_health, restart=lambda: restarts.append("kick")),
        environ={SELF_DEPLOY_ENV: "1"},
    )
    assert _git(checkout, "rev-parse", "HEAD") == sha
    assert ahead != sha
    assert result.attempt and result.attempt.status == "rolled_back"
    assert "rolled back" in result.summary
    assert sha[:8] in result.summary
    assert len(restarts) == 2


def test_dry_run_does_not_pull_install_or_restart(tmp_path):
    checkout, _origin, seed, sha = _linked_repos(tmp_path)
    ahead = _commit_file(seed, "docs.md", "# docs\n", "origin ahead")
    _git(seed, "push", "origin", "main")
    log = tmp_path / "attempts.jsonl"
    installed: list[str] = []
    restarts: list[str] = []
    result = run_cycle(
        checkout,
        log_path=log,
        hooks=_hooks(
            restart=lambda: restarts.append("kick"),
            install_python=lambda _repo: installed.append("pip"),
        ),
        environ={SELF_DEPLOY_ENV: "1", SELF_DEPLOY_DRY_RUN_ENV: "1"},
    )
    assert _git(checkout, "rev-parse", "HEAD") == sha
    assert ahead != sha
    assert result.attempt and result.attempt.status == "dry_run"
    assert result.attempt.dry_run is True
    assert "dry-run" in result.summary
    assert ahead[:8] in result.summary
    assert installed == []
    assert restarts == []


def test_lockfile_change_installs_python_deps(tmp_path):
    checkout, _origin, seed, _sha = _linked_repos(tmp_path)
    _commit_file(seed, "pyproject.toml", "[project]\nname='aiia'\n", "deps")
    _git(seed, "push", "origin", "main")
    pip_calls: list[str] = []
    result = run_cycle(
        checkout,
        log_path=tmp_path / "attempts.jsonl",
        hooks=_hooks(install_python=lambda repo: pip_calls.append(str(repo))),
        environ={SELF_DEPLOY_ENV: "1"},
    )
    assert result.attempt and result.attempt.status == "deployed"
    assert pip_calls == [str(checkout)]


def test_format_attempt_line_covers_outcomes():
    assert format_attempt_line(None) == "Mini deploy: none"
    assert "deployed abcabcab" in format_attempt_line(
        Attempt(status="deployed", sha="abcabcabdeadbeef")
    )
    assert "rolled back" in format_attempt_line(
        Attempt(status="rolled_back", previous_sha="aa" * 20, reason="/health failed")
    )
    assert "blocked — local commits" in format_attempt_line(
        Attempt(status="blocked", reason="local commits ahead of origin/main")
    )
    assert "dry-run would deploy" in format_attempt_line(
        Attempt(status="dry_run", sha="bb" * 20, dry_run=True)
    )


def test_verify_stack_requires_health_api_and_snapshot():
    ok, detail = verify_stack(
        brain="http://localhost:8100",
        cc="http://localhost:8200",
        http_get=_ok_http,
    )
    assert ok is True
    assert "health" in detail and "api" in detail and "snapshot" in detail
    bad, reason = verify_stack(
        brain="http://localhost:8100",
        cc="http://localhost:8200",
        http_get=_fail_health,
    )
    assert bad is False
    assert "health" in reason


def test_untracked_files_do_not_block_fast_forward(tmp_path):
    checkout, _origin, seed, _sha = _linked_repos(tmp_path)
    ahead = _commit_file(seed, "docs.md", "# docs\n", "origin ahead")
    _git(seed, "push", "origin", "main")
    (checkout / "scratch.tmp").write_text("untracked\n")
    result = run_cycle(
        checkout,
        log_path=tmp_path / "attempts.jsonl",
        hooks=_hooks(),
        environ={SELF_DEPLOY_ENV: "1"},
    )
    assert _git(checkout, "rev-parse", "HEAD") == ahead
    assert result.attempt and result.attempt.status == "deployed"


def test_inspect_git_on_real_checkout(tmp_path):
    checkout, _origin, seed, sha = _linked_repos(tmp_path)
    _git(checkout, "fetch", "origin")
    state = inspect_git(checkout)
    assert state.head == sha
    assert state.branch == "main"
    assert state.behind == 0
    assert state.local_ahead == 0
    _commit_file(seed, "n.md", "n\n", "ahead")
    _git(seed, "push", "origin", "main")
    _git(checkout, "fetch", "origin")
    later = inspect_git(checkout)
    assert later.behind == 1
    assert refuse_reason(later) is None
