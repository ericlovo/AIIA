"""Opt-in Mini self-deploy: fast-forward origin/main between BD slots.

Default off. The Command Center scheduler runs this as the ``self_deploy``
task. It never force-pushes, never discards uncommitted work, and only
``git reset --hard`` as rollback of a fast-forward this process just made.

A deploy must not interrupt a BD research slot: weekdays 08:00–18:00
America/Chicago, :00/:30. Outside those hours, or in a gap with no job
running, it may proceed. This module does not read or write BD live config.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

logger = logging.getLogger("aiia.self_deploy")
# Captured at import so a live process can write this supervisor after a
# fast-forward, even though the file on disk is already the new revision.
_SUPERVISOR_SOURCE = Path(__file__).read_text(encoding="utf-8")

SELF_DEPLOY_ENV = "AIIA_SELF_DEPLOY"
SELF_DEPLOY_DRY_RUN_ENV = "AIIA_SELF_DEPLOY_DRY_RUN"
LAUNCHD_LABEL_ENV = "AIIA_SELF_DEPLOY_LAUNCHD_LABEL"
LOG_ENV = "AIIA_SELF_DEPLOY_LOG"
DEFAULT_LAUNCHD_LABEL = "com.aiia.brain"
INGEST_SOURCE = "self_deploy"
BD_ZONE = "America/Chicago"
BD_WEEKDAY_START = 8
BD_WEEKDAY_END = 18
BD_SLOT_MINUTES = (0, 30)
SLOT_GUARD_SECONDS = 90
VERIFY_ATTEMPTS = 30
VERIFY_PAUSE_SECONDS = 2.0
RESTART_DELAY_SECONDS = 5.0
PYTHON_DEP_FILES = frozenset(
    {
        "pyproject.toml",
        "uv.lock",
        "poetry.lock",
        "Pipfile.lock",
        "requirements.txt",
        "requirements-dev.txt",
        "requirements.lock",
    }
)
NODE_LOCK_NAMES = frozenset({"package-lock.json", "pnpm-lock.yaml", "yarn.lock"})
FORBIDDEN_GIT = frozenset(
    {
        "push",
        "rebase",
        "filter-branch",
        "filter-repo",
    }
)
ACTIVE_JOB_STATES = frozenset({"leased", "running"})
SNAPSHOT_OK_KEYS = frozenset({"timestamp", "bots", "jobs", "kill_switch", "mode", "job_counts"})

GitRunner = Callable[..., str]
HttpGet = Callable[[str], tuple[int, Any]]
Restarter = Callable[[], None]
Installer = Callable[[Sequence[str]], None]


def flag_enabled(environ: Mapping[str, str] | None, name: str) -> bool:
    raw = (os.environ if environ is None else environ).get(name, "")
    return str(raw).strip() == "1"


def self_deploy_enabled(environ: Mapping[str, str] | None = None) -> bool:
    return flag_enabled(environ, SELF_DEPLOY_ENV)


def self_deploy_dry_run(environ: Mapping[str, str] | None = None) -> bool:
    return flag_enabled(environ, SELF_DEPLOY_DRY_RUN_ENV)


def launchd_label(environ: Mapping[str, str] | None = None) -> str:
    raw = (os.environ if environ is None else environ).get(LAUNCHD_LABEL_ENV, "")
    return str(raw).strip() or DEFAULT_LAUNCHD_LABEL


def default_log_path(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    override = str(env.get(LOG_ENV, "")).strip()
    if override:
        return Path(override)
    return Path.home() / ".aiia" / "self-deploy" / "attempts.jsonl"


def brain_url(environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    return str(env.get("AIIA_URL") or env.get("LOCAL_BRAIN_URL") or "http://localhost:8100").rstrip(
        "/"
    )


def command_center_url(environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    explicit = str(env.get("COMMAND_CENTER_URL", "")).strip()
    if explicit:
        return explicit.rstrip("/")
    base = brain_url(env)
    if ":8100" in base:
        return base.replace(":8100", ":8200")
    return "http://localhost:8200"


@dataclass
class GitState:
    head: str
    origin: str
    branch: str
    dirty: str
    local_ahead: int
    behind: int


@dataclass
class GapDecision:
    ok: bool
    reason: str


@dataclass
class Attempt:
    status: str
    sha: str | None = None
    previous_sha: str | None = None
    reason: str = ""
    dry_run: bool = False
    at: str = ""

    def __post_init__(self) -> None:
        if not self.at:
            self.at = datetime.now(timezone.utc).isoformat()


def run_git(repo: str | Path, *args: str, check: bool = True) -> str:
    """Local git only. Refuses push/rebase/filter. Never prompts for credentials."""
    if not args:
        raise ValueError("git command required")
    if args[0] in FORBIDDEN_GIT or any(a == "--force" or a.startswith("--force") for a in args):
        raise RuntimeError(f"refused git {' '.join(args)}")
    if args[0] == "reset" and "--hard" not in args:
        raise RuntimeError(f"refused git {' '.join(args)}")
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "echo"}
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if check and result.returncode != 0:
        err = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"git {' '.join(args)} failed: {err}")
    return (result.stdout or "").strip()


def inspect_git(repo: str | Path, git: GitRunner | None = None) -> GitState:
    run = git or (lambda *args, **kwargs: run_git(repo, *args))
    head = run("rev-parse", "HEAD")
    branch = run("rev-parse", "--abbrev-ref", "HEAD")
    origin = run("rev-parse", "origin/main")
    dirty = run("status", "--porcelain", "--untracked-files=no")
    ahead = int((run("rev-list", "--count", "origin/main..HEAD") or "0").strip() or "0")
    behind = int((run("rev-list", "--count", "HEAD..origin/main") or "0").strip() or "0")
    return GitState(
        head=head,
        origin=origin,
        branch=branch,
        dirty=dirty,
        local_ahead=ahead,
        behind=behind,
    )


def refuse_reason(state: GitState) -> str | None:
    """Why a fast-forward is unsafe. None means the tree may ff-only."""
    if state.branch != "main":
        return f"not on main (branch {state.branch})"
    if state.dirty.strip():
        return "uncommitted tracked changes"
    if state.local_ahead > 0:
        return "local commits ahead of origin/main"
    return None


def conductor_hours_open(now: datetime) -> bool:
    local = now.astimezone(ZoneInfo(BD_ZONE))
    if local.weekday() >= 5:
        return False
    return BD_WEEKDAY_START <= local.hour < BD_WEEKDAY_END


def _slot_bounds(local: datetime) -> tuple[int, int]:
    """Seconds into the current :00/:30 slot, and seconds until the next one."""
    slot_minute = 0 if local.minute < 30 else 30
    into = (local.minute - slot_minute) * 60 + local.second
    if local.minute < 30:
        until = (30 - local.minute) * 60 - local.second
    else:
        until = (60 - local.minute) * 60 - local.second
    return into, until


def snapshot_has_active_job(payload: Mapping[str, Any] | None) -> bool:
    if not payload:
        return False
    counts = payload.get("job_counts") or {}
    if int(counts.get("running") or 0) or int(counts.get("leased") or 0):
        return True
    banner = (payload.get("status_banner") or {}).get("state")
    if banner == "running":
        return True
    for job in payload.get("jobs") or []:
        if isinstance(job, dict) and job.get("state") in ACTIVE_JOB_STATES:
            return True
    for bot in payload.get("bots") or []:
        if not isinstance(bot, dict):
            continue
        bot_counts = bot.get("counts") or {}
        if bot_counts.get("running") or bot_counts.get("leased"):
            return True
    activity = payload.get("model_activity") or {}
    if isinstance(activity, dict):
        for provider in activity.values():
            if isinstance(provider, dict) and provider.get("active_jobs"):
                return True
    return False


def bd_slot_gap(
    now: datetime,
    snapshot: Mapping[str, Any] | None,
    *,
    snapshot_error: str | None = None,
) -> GapDecision:
    """Safe to restart only between BD slots, or outside conductor hours."""
    running = snapshot_has_active_job(snapshot)
    if running:
        return GapDecision(False, "BD job running")
    open_hours = conductor_hours_open(now)
    if snapshot_error and open_hours:
        return GapDecision(
            False, f"BD snapshot unavailable during conductor hours: {snapshot_error}"
        )
    if not open_hours:
        return GapDecision(True, "outside conductor hours")
    local = now.astimezone(ZoneInfo(BD_ZONE))
    into, until = _slot_bounds(local)
    if into < SLOT_GUARD_SECONDS:
        return GapDecision(False, "waiting for BD slot to start or pass")
    if until < SLOT_GUARD_SECONDS:
        return GapDecision(False, "waiting for next BD slot to pass")
    return GapDecision(True, "gap between BD slots")


def lockfiles_changed(changed: Sequence[str]) -> tuple[bool, list[str]]:
    python = False
    node_dirs: list[str] = []
    for name in changed:
        base = Path(name).name
        if name in PYTHON_DEP_FILES or base in PYTHON_DEP_FILES:
            python = True
        if base in NODE_LOCK_NAMES:
            parent = str(Path(name).parent)
            node_dirs.append("." if parent in {".", ""} else parent)
    return python, node_dirs


def format_attempt_line(attempt: Attempt | Mapping[str, Any] | None) -> str:
    if not attempt:
        return "Mini deploy: none"
    data = attempt if isinstance(attempt, Mapping) else asdict(attempt)
    status = str(data.get("status") or "")
    sha = str(data.get("sha") or "")[:8]
    previous = str(data.get("previous_sha") or "")[:8]
    reason = str(data.get("reason") or "").strip()
    dry = bool(data.get("dry_run"))
    if status == "deployed":
        prefix = "Mini deploy: dry-run would deploy" if dry else "Mini deploy: deployed"
        return f"{prefix} {sha}".rstrip()
    if status == "rolled_back":
        text = f"Mini deploy: rolled back {previous or sha}"
        if reason:
            text += f" — {reason}"
        return text
    if status == "blocked":
        text = "Mini deploy: blocked"
        if reason:
            text += f" — {reason}"
        return text
    if status == "dry_run":
        return f"Mini deploy: dry-run would deploy {sha}".rstrip()
    if reason:
        return f"Mini deploy: {status} — {reason}"
    return f"Mini deploy: {status or 'none'}"


def format_studio_text(attempt: Attempt) -> str:
    return format_attempt_line(attempt)


def record_attempt(path: Path, attempt: Attempt) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(attempt), default=str) + "\n")


def load_attempts(path: Path) -> list[Attempt]:
    if not path.exists():
        return []
    rows: list[Attempt] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        rows.append(
            Attempt(
                status=str(data.get("status") or ""),
                sha=data.get("sha"),
                previous_sha=data.get("previous_sha"),
                reason=str(data.get("reason") or ""),
                dry_run=bool(data.get("dry_run")),
                at=str(data.get("at") or ""),
            )
        )
    return rows


def latest_attempt_since(
    attempts: Sequence[Attempt],
    *,
    now: datetime | None = None,
    window: timedelta = timedelta(hours=24),
) -> Attempt | None:
    clock = now or datetime.now(timezone.utc)
    if clock.tzinfo is None:
        clock = clock.replace(tzinfo=timezone.utc)
    cutoff = clock - window
    chosen: Attempt | None = None
    for attempt in attempts:
        stamp = _attempt_stamp(attempt)
        if stamp is None:
            continue
        if stamp >= cutoff:
            chosen = attempt
    return chosen


def latest_attempt_on_date(
    attempts: Sequence[Attempt],
    date: str,
    *,
    zone: str = BD_ZONE,
) -> Attempt | None:
    """Most recent attempt whose timestamp falls on this local calendar date."""
    rows = tuple(item for item in attempts if isinstance(item, Attempt))
    try:
        year, month, day = (int(part) for part in date.split("-", 2))
        start = datetime(year, month, day, tzinfo=ZoneInfo(zone))
    except (ValueError, TypeError):
        return latest_attempt_since(rows)
    end = start + timedelta(days=1)
    chosen: Attempt | None = None
    for attempt in rows:
        stamp = _attempt_stamp(attempt)
        if stamp is None:
            continue
        if start <= stamp < end:
            chosen = attempt
    return chosen


def _attempt_stamp(attempt: Attempt) -> datetime | None:
    try:
        stamp = datetime.fromisoformat(attempt.at.replace("Z", "+00:00"))
    except ValueError:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp


def http_get_json(url: str, timeout: float = 10.0) -> tuple[int, Any]:
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            code = int(response.getcode() or 0)
    except urllib.error.HTTPError as exc:
        return int(exc.code), (exc.read() or b"").decode("utf-8", "replace")[:200]
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"{url}: {exc}") from exc
    try:
        return code, json.loads(raw.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return code, raw.decode("utf-8", "replace")[:200]


def verify_stack(
    *,
    brain: str,
    cc: str,
    http_get: HttpGet | None = None,
) -> tuple[bool, str]:
    getter = http_get or http_get_json
    checks = (
        ("health", f"{brain}/health", _brain_health_ok),
        ("api", f"{cc}/api/health", _cc_health_ok),
        ("snapshot", f"{cc}/api/bd/snapshot", _snapshot_ok),
    )
    details: list[str] = []
    for name, url, predicate in checks:
        try:
            code, body = getter(url)
        except Exception as exc:
            return False, f"{name} failed ({exc})"
        ok, detail = predicate(code, body)
        if not ok:
            return False, f"{name} failed ({detail})"
        details.append(f"{name} ok")
    return True, ", ".join(details)


def _brain_health_ok(code: int, body: Any) -> tuple[bool, str]:
    if code != 200:
        return False, f"HTTP {code}"
    if isinstance(body, dict):
        status = str(body.get("status") or "").lower()
        if status and status not in {"online", "ok", "healthy"}:
            return False, f"status={status}"
        return True, "ok"
    return False, "non-json"


def _cc_health_ok(code: int, body: Any) -> tuple[bool, str]:
    if code != 200:
        return False, f"HTTP {code}"
    return True, "ok"


def _snapshot_ok(code: int, body: Any) -> tuple[bool, str]:
    if code != 200:
        return False, f"HTTP {code}"
    if not isinstance(body, dict):
        return False, "non-json"
    if not SNAPSHOT_OK_KEYS.intersection(body):
        return False, "missing snapshot keys"
    return True, "ok"


def fetch_snapshot(
    cc: str, http_get: HttpGet | None = None
) -> tuple[dict[str, Any] | None, str | None]:
    getter = http_get or http_get_json
    try:
        code, body = getter(f"{cc}/api/bd/snapshot")
    except Exception as exc:
        return None, str(exc)[:200]
    if code != 200 or not isinstance(body, dict):
        return None, f"HTTP {code}"
    return body, None


def kickstart_launchd(label: str, uid: int | None = None) -> None:
    user = os.getuid() if uid is None else uid
    target = f"gui/{user}/{label}"
    result = subprocess.run(
        ["launchctl", "kickstart", "-k", target],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        err = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"launchctl kickstart {target} failed: {err}")


def rollback_fast_forward(
    repo: str | Path, previous_sha: str, git: GitRunner | None = None
) -> None:
    """Undo our own ff-only pull. Refuses if the tree grew local work."""
    run = git or (lambda *args, **kwargs: run_git(repo, *args))
    dirty = run("status", "--porcelain", "--untracked-files=no")
    if dirty.strip():
        raise RuntimeError("rollback refused: tracked changes after deploy")
    run("merge-base", "--is-ancestor", previous_sha, "HEAD")
    run("reset", "--hard", previous_sha)


def changed_paths(repo: str | Path, old: str, new: str, git: GitRunner | None = None) -> list[str]:
    run = git or (lambda *args, **kwargs: run_git(repo, *args))
    output = run("diff", "--name-only", f"{old}..{new}")
    return [line for line in output.splitlines() if line.strip()]


def install_python_deps(repo: str | Path, extras: str = ".[dev]") -> None:
    spec = extras if extras.startswith(".") else f".{extras}"
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-e", spec],
        cwd=str(repo),
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        err = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"pip install failed: {err[:400]}")


def install_node_deps(repo: str | Path, directory: str) -> None:
    result = subprocess.run(
        ["npm", "ci", "--prefix", directory],
        cwd=str(repo),
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        err = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"npm ci failed in {directory}: {err[:400]}")


@dataclass
class DeployHooks:
    git: GitRunner | None = None
    http_get: HttpGet | None = None
    restart: Restarter | None = None
    install_python: Callable[[str | Path], None] | None = None
    install_node: Callable[[str | Path, str], None] | None = None
    sleep: Callable[[float], None] = time.sleep
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
    spawn_supervisor: Callable[[dict[str, Any]], None] | None = None
    ingest: Callable[[Attempt], None] | None = None
    emit_blocker: Callable[[Attempt], None] | None = None
    verify_attempts: int = VERIFY_ATTEMPTS
    verify_pause: float = VERIFY_PAUSE_SECONDS


@dataclass
class CycleResult:
    summary: str
    attempt: Attempt | None = None
    deferred: bool = False
    disabled: bool = False


def _maybe_surface(hooks: DeployHooks, attempt: Attempt) -> None:
    if hooks.ingest:
        hooks.ingest(attempt)
    if attempt.status in {"blocked", "rolled_back"} and hooks.emit_blocker:
        hooks.emit_blocker(attempt)


def run_cycle(
    repo: str | Path,
    *,
    log_path: Path,
    environ: Mapping[str, str] | None = None,
    hooks: DeployHooks | None = None,
    fetch: bool = True,
) -> CycleResult:
    """One scheduler tick. Disabled/dry-run/live share this path."""
    env = os.environ if environ is None else environ
    hooks = hooks or DeployHooks()
    if not self_deploy_enabled(env):
        return CycleResult("self-deploy disabled (AIIA_SELF_DEPLOY!=1)", disabled=True)
    dry = self_deploy_dry_run(env)
    git = hooks.git or (lambda *args, **kwargs: run_git(repo, *args))
    if fetch:
        git("fetch", "origin")
    state = inspect_git(repo, git=git)
    blocked = refuse_reason(state)
    if blocked:
        attempt = Attempt(
            status="blocked",
            sha=state.head,
            previous_sha=state.head,
            reason=blocked,
            dry_run=dry,
        )
        record_attempt(log_path, attempt)
        _maybe_surface(hooks, attempt)
        return CycleResult(format_attempt_line(attempt), attempt=attempt)
    if state.behind == 0:
        return CycleResult(
            f"self-deploy up to date at {state.head[:8]}",
        )
    cc = command_center_url(env)
    snapshot, snap_err = fetch_snapshot(cc, http_get=hooks.http_get)
    gap = bd_slot_gap(hooks.now(), snapshot, snapshot_error=snap_err)
    if not gap.ok:
        return CycleResult(f"deferred: {gap.reason}", deferred=True)
    if dry:
        attempt = Attempt(
            status="dry_run",
            sha=state.origin,
            previous_sha=state.head,
            reason=f"would fast-forward {state.head[:8]}→{state.origin[:8]}",
            dry_run=True,
        )
        record_attempt(log_path, attempt)
        _maybe_surface(hooks, attempt)
        return CycleResult(format_attempt_line(attempt), attempt=attempt)

    previous = state.head
    target = state.origin
    git("pull", "--ff-only", "origin", "main")
    head = git("rev-parse", "HEAD")
    if head != target and head != previous:
        # Fast-forward landed somewhere unexpected; still treat as new HEAD.
        target = head
    files = changed_paths(repo, previous, head, git=git)
    python_changed, node_dirs = lockfiles_changed(files)
    try:
        if python_changed:
            (hooks.install_python or install_python_deps)(repo)
        for directory in node_dirs:
            (hooks.install_node or install_node_deps)(repo, directory)
    except Exception as exc:
        rollback_fast_forward(repo, previous, git=git)
        attempt = Attempt(
            status="rolled_back",
            sha=previous,
            previous_sha=previous,
            reason=f"install failed: {exc}",
        )
        record_attempt(log_path, attempt)
        _maybe_surface(hooks, attempt)
        return CycleResult(format_attempt_line(attempt), attempt=attempt)

    payload = {
        "repo": str(repo),
        "previous_sha": previous,
        "target_sha": head,
        "python_changed": python_changed,
        "node_dirs": node_dirs,
        "log_path": str(log_path),
        "brain_url": brain_url(env),
        "cc_url": cc,
        "label": launchd_label(env),
        "lockfiles_changed": python_changed or bool(node_dirs),
    }
    if hooks.spawn_supervisor:
        hooks.spawn_supervisor(payload)
        return CycleResult(
            f"restarting to {head[:8]} after {previous[:8]}",
        )
    return _verify_or_rollback(
        repo,
        previous_sha=previous,
        target_sha=head,
        log_path=log_path,
        hooks=hooks,
        python_changed=python_changed,
        node_dirs=node_dirs,
        restart_first=True,
        environ=env,
    )


def _verify_or_rollback(
    repo: str | Path,
    *,
    previous_sha: str,
    target_sha: str,
    log_path: Path,
    hooks: DeployHooks,
    python_changed: bool,
    node_dirs: Sequence[str],
    restart_first: bool,
    environ: Mapping[str, str] | None,
) -> CycleResult:
    env = os.environ if environ is None else environ
    git = hooks.git or (lambda *args, **kwargs: run_git(repo, *args))
    if restart_first and hooks.restart:
        hooks.restart()
    ok, detail = _poll_verify(hooks, env)
    if ok:
        attempt = Attempt(
            status="deployed",
            sha=target_sha,
            previous_sha=previous_sha,
            reason=detail,
        )
        record_attempt(log_path, attempt)
        _maybe_surface(hooks, attempt)
        return CycleResult(format_attempt_line(attempt), attempt=attempt)

    rollback_fast_forward(repo, previous_sha, git=git)
    try:
        if python_changed:
            (hooks.install_python or install_python_deps)(repo)
        for directory in node_dirs:
            (hooks.install_node or install_node_deps)(repo, directory)
    except Exception as exc:
        logger.warning("reinstall after rollback failed: %s", exc)
    if hooks.restart:
        hooks.restart()
    rolled_ok, rolled_detail = _poll_verify(hooks, env)
    reason = detail
    if not rolled_ok:
        reason = f"{detail}; rollback verify failed ({rolled_detail})"
    attempt = Attempt(
        status="rolled_back",
        sha=previous_sha,
        previous_sha=previous_sha,
        reason=reason,
    )
    record_attempt(log_path, attempt)
    _maybe_surface(hooks, attempt)
    return CycleResult(format_attempt_line(attempt), attempt=attempt)


def _poll_verify(hooks: DeployHooks, env: Mapping[str, str]) -> tuple[bool, str]:
    last = "verify not run"
    attempts = max(1, hooks.verify_attempts)
    for _ in range(attempts):
        ok, last = verify_stack(
            brain=brain_url(env),
            cc=command_center_url(env),
            http_get=hooks.http_get,
        )
        if ok:
            return True, last
        hooks.sleep(hooks.verify_pause)
    return False, last


def write_supervisor_script(destination: Path, source: str | None = None) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(source or _SUPERVISOR_SOURCE, encoding="utf-8")
    return destination


def spawn_detached_supervisor(python: str, script: Path, payload_path: Path) -> None:
    subprocess.Popen(
        [python, str(script), "supervise", str(payload_path)],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
    )


def supervise_from_payload(
    payload: Mapping[str, Any], *, hooks: DeployHooks | None = None
) -> CycleResult:
    hooks = hooks or DeployHooks()
    delay = float(payload.get("delay") or RESTART_DELAY_SECONDS)
    hooks.sleep(delay)
    repo = payload["repo"]
    if hooks.restart is None:
        hooks.restart = lambda: kickstart_launchd(
            str(payload.get("label") or DEFAULT_LAUNCHD_LABEL)
        )
    return _verify_or_rollback(
        repo,
        previous_sha=str(payload["previous_sha"]),
        target_sha=str(payload["target_sha"]),
        log_path=Path(str(payload["log_path"])),
        hooks=hooks,
        python_changed=bool(payload.get("python_changed")),
        node_dirs=list(payload.get("node_dirs") or []),
        restart_first=True,
        environ=None,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] != "supervise":
        sys.stderr.write("usage: self_deploy.py supervise <payload.json>\n")
        return 2
    payload_path = Path(args[1])
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    result = supervise_from_payload(payload)
    logger.info("%s", result.summary)
    return 0 if result.attempt and result.attempt.status == "deployed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
