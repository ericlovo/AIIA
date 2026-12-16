"""
AIIA Autonomous Task Runner — Scheduled background tasks for AIIA.

Gives AIIA autonomy: health journaling, repo sync, memory consolidation,
daily briefs. Tasks run serially to avoid resource contention on Mac Mini.

Tasks call AIIA via HTTP (port 8100) — no direct ChromaDB imports.
State persisted to task_data.json. Progress broadcast via WebSocket for
console visualization.

Usage:
    task_runner = TaskRunner(broadcast_fn=manager.broadcast, repo_path="/path/to/repo", monitor_state=monitor)
    task_runner.load_state()
    asyncio.create_task(task_runner.run_loop())
"""

import asyncio
import hashlib
import json
import logging
import os
import re
import sys
import time
from collections.abc import Callable, Coroutine, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from local_brain.command_center import daily_digest, lead_digest, self_deploy, slack_memory_posts
from local_brain.command_center.memory_inbox import LOCAL_PROPOSAL_SOURCES
from local_brain.scripts.daily_report import generate_report

logger = logging.getLogger("aiia.tasks")

# Built-in test runner: pytest decides collection under this root (conftest.py
# owns the ignore list), and a suite that never ran is a runner failure.
TEST_ROOT = "local_brain/tests"
TEST_RUNNER_TIMEOUT = 300
# A scheduled post can wait for the serial GitHub reads within each repo.
DAILY_DIGEST_SOURCE_TIMEOUT_SECONDS = 60.0
# Caller stays above the Brain's Ollama deadline (Mini sets OLLAMA_TIMEOUT=300;
# the library default is 120). A shorter client timeout hid the 504 for weeks.
DAILY_BRIEF_TIMEOUT_SECONDS = 330.0
# 32k ctx + a cold qwen3:8b load spent the entire 300s deadline on the 07:00
# brief. The brief already ships its evidence; do not also retrieve RAG or
# allocate a 32k window. One tighter retry follows a 504 / timeout.
DAILY_BRIEF_NUM_CTX = 8192
DAILY_BRIEF_RETRY_NUM_CTX = 4096
DAILY_BRIEF_MAX_TOKENS = 1024
DAILY_BRIEF_RETRY_MAX_TOKENS = 512
DAILY_BRIEF_CONTEXT = (
    "You are AIIA generating the morning briefing for the development team. "
    "Be concise, actionable, and specific. Use the 4-section format requested. "
    "Prioritize recommendations based on revenue impact and client deadlines."
)

_SUMMARY_COUNT = re.compile(r"(\d+) (passed|failed|error)")


def daily_brief_ask_body(prompt: str, *, retry: bool = False) -> dict[str, Any]:
    """Bounded /v1/aiia/ask payload for the scheduled morning brief."""
    return {
        "question": prompt,
        "context": DAILY_BRIEF_CONTEXT,
        # The task already assembled commits, health, WIP and memories.
        "n_results": 0,
        "max_tokens": DAILY_BRIEF_RETRY_MAX_TOKENS if retry else DAILY_BRIEF_MAX_TOKENS,
        "num_ctx": DAILY_BRIEF_RETRY_NUM_CTX if retry else DAILY_BRIEF_NUM_CTX,
        "include_sessions": False,
        # qwen3 thinks by default and spends the budget on hidden reasoning.
        "think": False,
        "warmup": not retry,
    }


def is_generation_timeout(exc: BaseException) -> bool:
    """True when Brain generation hit its Ollama deadline or the client did."""
    if isinstance(exc, (httpx.TimeoutException, TimeoutError, asyncio.TimeoutError)):
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    if "timeout" in type(exc).__name__.lower() or "timed out" in text:
        return True
    if "local_model_timeout" in text:
        return True
    return "http 504" in text


def is_configured_monitor_service(svc: dict[str, Any]) -> bool:
    """True when a monitor probe is in play (not an opt-in service left unset)."""
    return bool(svc.get("configured", True)) and svc.get("status") != "not_configured"


def classify_monitor_services(
    services: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Split a monitor snapshot into probed, skipped (not_configured), and real failures."""
    probed: dict[str, Any] = {}
    skipped: dict[str, Any] = {}
    failures: list[str] = []
    for sid, svc in services.items():
        if not is_configured_monitor_service(svc):
            skipped[sid] = svc
            continue
        probed[sid] = svc
        if svc.get("status") in {"offline", "degraded"}:
            failures.append(str(svc.get("name", sid)))
    return probed, skipped, failures


def format_service_health_line(sid: str, svc: dict[str, Any]) -> str:
    status = svc.get("status", "unknown")
    uptime = svc.get("uptime_pct")
    uptime_str = f", {uptime}% uptime" if uptime is not None else ""
    avg_rt = svc.get("avg_response_time_ms")
    rt_str = f", avg {avg_rt}ms" if avg_rt else ""
    return f"{svc.get('name', sid)}: {status}{uptime_str}{rt_str}"


def format_brief_platform_health(services: dict[str, Any]) -> tuple[str, list[str]]:
    """Prompt-ready health block. Skipped probes must not be treated as offline."""
    probed, skipped, failures = classify_monitor_services(services)
    lines: list[str] = []
    if probed:
        lines.append("Configured services:")
        for sid, svc in probed.items():
            lines.append(f"  - {format_service_health_line(sid, svc)}")
    else:
        lines.append("Configured services: none reporting")
    if skipped:
        lines.append(
            "Skipped (not_configured — opt-in probes that were not run; "
            "not offline; do not recommend recovery):"
        )
        for sid, svc in skipped.items():
            lines.append(f"  - {svc.get('name', sid)}: not_configured")
    if failures:
        lines.append("Real failures (configured services only): " + ", ".join(failures))
    else:
        lines.append("Real failures (configured services only): none")
    return "\n".join(lines), failures


def partial_daily_brief(
    *,
    reason: str,
    commits_section: str,
    health_section: str,
    token_section: str,
    wip_section: str,
    priorities_section: str,
    kb_docs: int,
    kb_delta: int,
    total_memories: int,
    mem_delta: int,
    model: str,
) -> str:
    """Evidence-only brief when /v1/aiia/ask cannot generate the narrative."""
    kb_sign = "+" if kb_delta >= 0 else ""
    mem_sign = "+" if mem_delta >= 0 else ""
    return (
        f"## 1. Shipped Code (by product)\n{commits_section}\n\n"
        "## 2. Priority Recommendations\n"
        f"Unavailable — AIIA generation failed ({reason}). "
        "Use WIP and project priorities below.\n\n"
        f"WORK IN PROGRESS:\n{wip_section}\n\n"
        f"PROJECT PRIORITIES:\n{priorities_section}\n\n"
        f"## 3. Platform Health\n{health_section}\n\n"
        "## 4. Key Numbers\n"
        f"{token_section}\n"
        f"KB STATS: {kb_docs} docs ({kb_sign}{kb_delta}), "
        f"{total_memories} memories ({mem_sign}{mem_delta}), model: {model}\n\n"
        f"Note: Generated narrative section was unavailable ({reason}). "
        "This is a partial brief from gathered evidence only."
    )


def cron_zone(defn: dict) -> ZoneInfo:
    """A cron task's wall clock. UTC unless the definition names a zone."""
    try:
        return ZoneInfo(defn.get("schedule_tz") or "UTC")
    except ZoneInfoNotFoundError:
        return ZoneInfo("UTC")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _cron_local_slot(defn: dict, now: datetime) -> datetime:
    """Today's scheduled wall-clock instant in the task's zone (may be in the future)."""
    local = now.astimezone(cron_zone(defn))
    return local.replace(
        hour=defn["schedule_cron_hour"],
        minute=defn.get("schedule_cron_minute", 0),
        second=0,
        microsecond=0,
    )


def cron_target(defn: dict, now: datetime) -> datetime:
    """The most recent scheduled time at or before `now`, as an aware UTC datetime."""
    local = now.astimezone(cron_zone(defn))
    target = _cron_local_slot(defn, now)
    if target > local:
        target -= timedelta(days=1)
    return target.astimezone(timezone.utc)


def cron_next(defn: dict, now: datetime) -> datetime:
    """The next scheduled instant at or after `now`, as an aware UTC datetime."""
    local = now.astimezone(cron_zone(defn))
    today = _cron_local_slot(defn, now)
    if local < today:
        return today.astimezone(timezone.utc)
    return (today + timedelta(days=1)).astimezone(timezone.utc)


def _aware(stamp: datetime) -> datetime:
    return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp


def cron_is_due(defn: dict, now: datetime, last_run: str | None) -> bool:
    """True when today's local slot has opened and this task has not run on that local date.

    Catch-up after a restart is at most once per task per local day, keyed by the
    target date in `schedule_tz`. A run before today's slot does not happen, so an
    early restart cannot steal the day's slot and fire again at the wall-clock time.
    Yesterday's last_run still counts for yesterday even if the hour moved (the
    Daily Brief 08:00 UTC → 07:00 Chicago change), so that morning is one brief.
    """
    zone = cron_zone(defn)
    local = now.astimezone(zone)
    if local < _cron_local_slot(defn, now):
        return False
    if last_run is None:
        return True
    last_dt = _aware(datetime.fromisoformat(last_run)).astimezone(zone)
    return last_dt.date() < local.date()


def cron_label(defn: dict) -> str:
    return (
        f"daily {defn['schedule_cron_hour']:02d}:{defn.get('schedule_cron_minute', 0):02d} "
        f"{defn.get('schedule_tz') or 'UTC'}"
    )


def parse_pytest_summary(lines: list[str]) -> tuple[int, int, int]:
    """Counts from the last pytest summary line, e.g. ``3 passed, 1 failed, 2 errors in 1.2s``.

    Returns (passed, failed, errors). A line that only mentions the words
    without counts (an error message, a test id) is skipped.
    """
    for line in reversed(lines):
        found = _SUMMARY_COUNT.findall(line)
        if not found or " in " not in line:
            continue
        counts = {"passed": 0, "failed": 0, "error": 0}
        for number, word in found:
            counts[word] = int(number)
        return counts["passed"], counts["failed"], counts["error"]
    return 0, 0, 0


# ─────────────────────────────────────────────────────────────
# project_pulse — fetch project backlogs → prioritized cards
# ─────────────────────────────────────────────────────────────

PROJECTS_REGISTRY = os.getenv(
    "AIIA_PROJECTS_REGISTRY",
    str(Path.home() / ".aiia" / "eq_data" / "projects.json"),
)
_DEFAULT_HEADINGS = ["Backlog", "Next", "Up Next", "Roadmap", "Now", "TODO"]


def _load_project_registry() -> dict:
    """Load the project registry (see ~/.aiia/eq_data/projects.json)."""
    try:
        with open(PROJECTS_REGISTRY, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning("project registry unreadable (%s): %s", PROJECTS_REGISTRY, e)
        return {"projects": [], "ingest_headings": _DEFAULT_HEADINGS}


# Headings we must never ingest under, even if they also contain a capture
# keyword. Two families: already-done work, and explicitly-deferred / non-goal
# sections (a recommendation engine surfacing "Not now" items is inverted — it
# once surfaced Sanctuary's "never make autonomous clinical decisions" non-goal
# as work to build). Matched as substrings, checked BEFORE the include list.
_EXCLUDE_HEADINGS = (
    "shipped",
    "done",
    "complete",
    "changelog",
    "archive",
    "release notes",
    "not now",
    "non-goal",
    "nongoal",
    "non goal",
    "not doing",
    "won't",
    "wont",
    "out of scope",
    "out-of-scope",
    "someday",
    "deferred",
    "icebox",
    "parking lot",
    "future",
    "later",
    "won't do",
)


def _is_actionable(item: str) -> bool:
    """Filter worklog/changelog noise so only real backlog items become cards."""
    if len(item) < 8:
        return False
    if re.match(r"^\d{4}-\d{2}-\d{2}", item):  # dated worklog entry, not a task
        return False
    if re.match(r"^[0-9a-f]{7,40}\b", item):  # commit hash line
        return False
    low = item.lower()
    return not low.startswith(("see ", "note:", "e.g", "http", "todo:", "~"))


def _parse_backlog_items(text: str, headings: list[str], max_items: int = 40) -> list[str]:
    """Pull actionable bullet items that live UNDER a capture heading.

    The git-discipline gate: only content beneath an explicit heading (## Backlog,
    ## Next, ...) becomes a card, and never under a "done/shipped" heading. Checked
    items (- [x]) and worklog/changelog noise are skipped. Deeply-nested bullets
    (detail lines) are skipped — only top-level items become cards.
    """
    keywords = [h.lower() for h in (headings or _DEFAULT_HEADINGS)]
    items: list[str] = []
    capturing = False
    capture_level = 0
    for raw in text.splitlines():
        line = raw.rstrip()
        hm = re.match(r"^(#{1,6})\s+(.*)", line)
        if hm:
            level = len(hm.group(1))
            title = hm.group(2).strip().lower()
            if any(x in title for x in _EXCLUDE_HEADINGS):
                capturing = False
            elif any(re.search(rf"\b{re.escape(k)}\b", title) for k in keywords):
                capturing = True
                capture_level = level
            elif capturing and level <= capture_level:
                capturing = False
            continue
        if not capturing:
            continue
        bm = re.match(r"^(\s*)(?:[-*+]|\d+\.)\s+(.*)", line)
        if not bm:
            continue
        if len(bm.group(1)) >= 4:  # nested detail line, not a top-level item
            continue
        item = bm.group(2).strip()
        cb = re.match(r"^\[([ xX])\]\s*(.*)", item)
        if cb:
            if cb.group(1).lower() == "x":
                continue  # done — don't resurface
            item = cb.group(2).strip()
        item = item.strip("*_` ")
        if _is_actionable(item):
            items.append(item)
            if len(items) >= max_items:
                break
    return items


def _card_prompt(name: str, repo: str, rel: str, item: str, shipped: str) -> str:
    """A paste-ready coding prompt for the dashboard card."""
    parts = [
        f"Project: {name}  ·  Repo: {repo}",
        f"Source: {rel}",
        "",
        item,
        "",
        f"To start: cd {repo}",
    ]
    if shipped:
        parts += ["", "Recently shipped (context):", shipped]
    return "\n".join(parts)


_PRIORITY_ORDER = {"P0": 0, "P1": 1, "P2": 2, "P3": 3}


def _prerank(stories: list[dict]) -> list[dict]:
    """Cheap first pass so the LLM scores the *likely* top, not insertion order."""
    return sorted(
        stories,
        key=lambda s: (
            _PRIORITY_ORDER.get(s.get("priority", "P2"), 2),
            -float(s.get("priority_score") or 0),
            s.get("created_at", ""),
        ),
    )


def _render_backlog_doc(project_name: str, stories: list[dict]) -> str:
    """Canonical BACKLOG.md rendered FROM the store (dashboard = source of truth)."""
    rel = [
        s
        for s in stories
        if s.get("product") == project_name and s.get("status") in ("backlog", "active")
    ]
    rel.sort(
        key=lambda s: (
            _PRIORITY_ORDER.get(s.get("priority", "P2"), 2),
            -float(s.get("priority_score") or 0),
        )
    )
    out = [
        f"# {project_name} — Backlog",
        "",
        "> **Source of truth: the AIIA dashboard.** This file is generated by",
        "> `project_pulse`. Add or reprioritize items in the dashboard — edits here",
        "> are read-only context and will be overwritten on the next sync.",
        "",
    ]
    current = None
    for s in rel:
        p = s.get("priority", "P2")
        if p != current:
            out += ["", f"## {p}"]
            current = p
        line = f"- {s.get('title', '').strip()}"
        if s.get("status") == "active":
            line += "  _(in progress)_"
        out.append(line)
    return "\n".join(out).rstrip() + "\n"


AIIA_BASE_URL = os.getenv("AIIA_URL", "http://localhost:8100")
# Scheduled tasks call AIIA's authenticated endpoints — send the key the Brain
# enforces (LOCAL_BRAIN_API_KEY). Without this, every LLM/memory task 401s once
# auth is on. Empty dict if no key is configured (local Brain ignores the header).
_AIIA_KEY = os.getenv("LOCAL_BRAIN_API_KEY", "")
_AIIA_HEADERS = {"x-api-key": _AIIA_KEY} if _AIIA_KEY else {}
# Opt-in fast-forward of the Mini production checkout. Unset/anything other
# than 1 keeps repo_sync fetch-only so merges cannot silently deploy.
REPO_SYNC_PULL_ENV = "AIIA_REPO_SYNC_PULL"
TASK_DATA_FILE = Path(__file__).parent / "task_data.json"
MAX_RUN_HISTORY = 10
MAX_INSIGHTS = 50
SCHEDULER_INTERVAL = 10  # seconds between schedule checks

# ─────────────────────────────────────────────────────────────
# File indexing utilities (copied from bootstrap.py to avoid
# transitive ChromaDB/KnowledgeStore dependency)
# ─────────────────────────────────────────────────────────────

SKIP_DIRS = {
    "node_modules",
    "venv",
    ".venv",
    ".venv-ml",
    ".venv-default",
    "__pycache__",
    ".git",
    ".next",
    ".claude",
    "dist",
    "build",
    ".vercel",
    ".cache",
    "chroma",
    "orchestration",
    "deployments",
}

SKIP_EXTENSIONS = {
    ".pyc",
    ".pyo",
    ".egg",
    ".whl",
    ".so",
    ".dylib",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".ico",
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
    ".lock",
    ".map",
}

INDEXABLE_EXTENSIONS = {
    ".md",
    ".py",
    ".yaml",
    ".yml",
    ".txt",
    ".json",
    ".toml",
    ".cfg",
    ".ini",
    ".sh",
}

MAX_FILE_SIZE = 100_000
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200


def _should_index(filepath: str) -> bool:
    """Check if a file should be indexed."""
    path = Path(filepath)
    if any(part.startswith(".") for part in path.parts if part != "."):
        return False
    if any(skip in path.parts for skip in SKIP_DIRS):
        return False
    if path.suffix in SKIP_EXTENSIONS:
        return False
    if path.name.startswith(".env"):
        return False
    if path.suffix not in INDEXABLE_EXTENSIONS:
        return False
    try:
        if os.path.getsize(filepath) > MAX_FILE_SIZE:
            return False
    except OSError:
        return False
    return True


def _chunk_text(text: str, source: str) -> list[dict[str, Any]]:
    """Split text into overlapping chunks with deterministic IDs."""
    if len(text) <= CHUNK_SIZE:
        chunk_id = hashlib.sha256(f"{source}:0".encode()).hexdigest()[:16]
        return [{"id": chunk_id, "text": text, "source": source, "chunk_index": 0}]

    chunks = []
    start = 0
    chunk_index = 0

    while start < len(text):
        end = start + CHUNK_SIZE
        if end < len(text):
            para_break = text.rfind("\n\n", start + CHUNK_SIZE // 2, end)
            if para_break > start:
                end = para_break + 2
            else:
                line_break = text.rfind("\n", start + CHUNK_SIZE // 2, end)
                if line_break > start:
                    end = line_break + 1

        chunk = text[start:end].strip()
        if chunk:
            chunk_id = hashlib.sha256(f"{source}:{chunk_index}".encode()).hexdigest()[:16]
            chunks.append(
                {
                    "id": chunk_id,
                    "text": chunk,
                    "source": source,
                    "chunk_index": chunk_index,
                }
            )
            chunk_index += 1

        start = end - CHUNK_OVERLAP
        if start >= len(text):
            break

    return chunks


def _detect_doc_type(filepath: str) -> str:
    """Detect document type from file path."""
    path = Path(filepath)
    if path.suffix == ".md":
        return "documentation"
    if path.suffix in (".yaml", ".yml"):
        return "configuration"
    if path.suffix == ".py":
        if "agents" in path.parts:
            return "agent_code"
        if "routes" in path.parts:
            return "route_code"
        if "services" in path.parts:
            return "service_code"
        if "models" in path.parts:
            return "model_code"
        if "local_brain" in path.parts:
            return "local_brain_code"
        return "code"
    return "other"


# ─────────────────────────────────────────────────────────────
# Task Definitions
# ─────────────────────────────────────────────────────────────

TASK_DEFINITIONS = {
    "health_journal": {
        "name": "Health Journal",
        "description": "Snapshot monitor health into AIIA memory",
        "schedule_seconds": 3600,  # every hour
        "uses_llm": False,
    },
    "repo_sync": {
        "name": "Repo Sync",
        "description": (
            "Fetch origin, report how far HEAD is behind origin/main, re-index HEAD. "
            "Pull only if AIIA_REPO_SYNC_PULL=1"
        ),
        "schedule_seconds": 21600,  # every 6 hours
        "uses_llm": False,
    },
    "self_deploy": {
        "name": "Self Deploy",
        "description": (
            "Opt-in Mini fast-forward of origin/main between BD slots, with "
            "health verify and rollback. Off unless AIIA_SELF_DEPLOY=1"
        ),
        "schedule_seconds": 900,  # every 15 minutes
        "uses_llm": False,
    },
    "code_health": {
        "name": "Code Health",
        "description": "Lint, syntax check, track TODOs and code quality trends",
        "schedule_seconds": 10800,  # every 3 hours
        "uses_llm": False,
    },
    "learning_loop": {
        "name": "Learning Loop",
        "description": "Review recent code changes, extract patterns and decisions",
        "schedule_seconds": 14400,  # every 4 hours
        "uses_llm": True,
    },
    "test_runner": {
        "name": "Test Runner",
        "description": "Run test suite, track pass/fail trends",
        "schedule_seconds": 14400,  # every 4 hours
        "uses_llm": False,
    },
    "memory_digest": {
        "name": "Memory Digest",
        "description": "AIIA reviews her own memories for duplicates/conflicts",
        "schedule_cron_hour": 6,
        "schedule_cron_minute": 0,
        "uses_llm": True,
    },
    "daily_brief": {
        "name": "Daily Brief",
        "description": "Generate summary of git activity, health trends, KB growth",
        "schedule_cron_hour": 7,
        "schedule_cron_minute": 0,
        "schedule_tz": "America/Chicago",
        "uses_llm": True,
    },
    "daily_digest": {
        "name": "Daily Digest",
        "description": (
            "One status line per product (shipped / blocked / waiting), "
            "then decisions and a compressed agent footer"
        ),
        "schedule_cron_hour": 7,
        "schedule_cron_minute": 40,
        "schedule_tz": "America/Chicago",
        "uses_llm": False,
    },
    "weekly_default_status": {
        "name": "DefaultApp Weekly Status",
        "description": "Generate client delivery report: features shipped, bugs fixed, metrics",
        "schedule_seconds": 604800,  # 7 days
        "uses_llm": True,
    },
    "cross_tenant_analytics": {
        "name": "Cross-Tenant Analytics",
        "description": "Aggregate conversation patterns across tenants (read-only DB)",
        "schedule_cron_hour": 3,
        "schedule_cron_minute": 0,
        "uses_llm": True,
    },
    "security_scan": {
        "name": "Security Scan",
        "description": "Check Dependabot alerts, CI status, dependency vulnerabilities",
        "schedule_seconds": 21600,  # every 6 hours
        "uses_llm": False,
    },
    "ci_monitor": {
        "name": "CI Monitor",
        "description": "Poll GitHub Actions for failures, create action items",
        "schedule_seconds": 1800,  # every 30 minutes
        "uses_llm": False,
    },
    "project_pulse": {
        "name": "Project Pulse",
        "description": "Fetch project backlogs → roadmap stories → prioritized copy-paste cards",
        "schedule_seconds": 14400,  # every 4 hours
        "uses_llm": True,
    },
}


def repo_sync_pull_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """True only when AIIA_REPO_SYNC_PULL=1 — the Mini's opt-in fast-forward."""
    raw = (os.environ if environ is None else environ).get(REPO_SYNC_PULL_ENV, "")
    return raw.strip() == "1"


def format_repo_sync_summary(
    *,
    pull_enabled: bool,
    head_before: str,
    head_after: str,
    origin_sha: str | None,
    behind: int | None,
    fetch_note: str,
    verify_result: str | None,
    index_msg: str,
) -> str:
    """Summarize HEAD movement this run — never the stored index SHA vs origin."""
    if head_before == head_after:
        movement = f"HEAD {head_after[:8]} did not move"
    else:
        movement = f"HEAD {head_before[:8]}→{head_after[:8]}"

    origin_short = origin_sha[:8] if origin_sha else "origin/main"
    if behind is None:
        gap = "origin/main position unknown"
    elif behind == 0:
        gap = f"0 commits behind origin/main ({origin_short})"
    else:
        gap = f"{behind} commit(s) behind origin/main ({origin_short})"

    if pull_enabled:
        verify = verify_result or "not run"
        return (
            f"Pulled {head_before[:8]}→{head_after[:8]}; verify=/health {verify}. "
            f"{movement}. {gap}. {index_msg}"
        )
    return f"Fetch-only ({fetch_note}): {movement}. {gap}. {index_msg}"


# ─────────────────────────────────────────────────────────────
# TaskRunner
# ─────────────────────────────────────────────────────────────


class TaskRunFailure(RuntimeError):
    def __init__(self, summary: str, output: str):
        super().__init__(summary)
        self.output = output


class TaskRunner:
    """Manages scheduling, execution, progress, and persistence for AIIA tasks."""

    def __init__(
        self,
        broadcast_fn: Callable[[str, Any], Coroutine],
        repo_path: str,
        monitor_state: Any,
        action_queue: Any = None,
    ):
        self.broadcast = broadcast_fn
        self.repo_path = repo_path
        self.monitor_state = monitor_state
        self.action_queue = action_queue
        # Wired by server.py: callables the digest reads (agents, assignments,
        # today's run counts, the memory inbox). None until wired; the digest then fails loudly.
        self.studio_sources: dict[str, Callable[[], Any]] | None = None
        # Wired post-construction in server.py (they're defined after the runner):
        # project_pulse ingests project backlogs into the roadmap store and ranks
        # them with the prioritizer. Both may be None (task then no-ops safely).
        self.roadmap_store: Any = None
        self.story_prioritizer: Any = None
        self._running_task: str | None = None

        # Initialize task states
        self.tasks: dict[str, dict[str, Any]] = {}
        for task_id, defn in TASK_DEFINITIONS.items():
            self.tasks[task_id] = {
                "task_id": task_id,
                "name": defn["name"],
                "description": defn["description"],
                "uses_llm": defn.get("uses_llm", False),
                "status": "idle",
                "progress": 0,
                "current_step": "",
                "last_run": None,
                "last_result": None,
                "last_output": None,  # Full readable output (briefs, reports)
                "last_duration_ms": None,
                "next_run": None,
                "run_count": 0,
                "fail_count": 0,
                "run_history": [],
            }

        # Extra persistent state (e.g. last_commit_sha for repo_sync)
        self._extra: dict[str, Any] = {}

        # Task implementations
        self._implementations = {
            "health_journal": self._task_health_journal,
            "repo_sync": self._task_repo_sync,
            "self_deploy": self._task_self_deploy,
            "code_health": self._task_code_health,
            "learning_loop": self._task_learning_loop,
            "test_runner": self._task_test_runner,
            "memory_digest": self._task_memory_digest,
            "daily_brief": self._task_daily_brief,
            "daily_digest": self._task_daily_digest,
            "weekly_default_status": self._task_weekly_default_status,
            "cross_tenant_analytics": self._task_cross_tenant_analytics,
            "security_scan": self._task_security_scan,
            "ci_monitor": self._task_ci_monitor,
            "project_pulse": self._task_project_pulse,
        }

    # ─── Scheduling ──────────────────────────────────────────

    async def run_loop(self):
        """Main scheduler loop — checks every SCHEDULER_INTERVAL seconds."""
        await asyncio.sleep(5)  # let server finish startup
        logger.info(f"Task Runner started — {len(TASK_DEFINITIONS)} tasks registered")

        # Calculate initial next_run for all tasks
        for task_id in self.tasks:
            self._update_next_run(task_id)

        while True:
            try:
                if self._running_task is None:
                    due_task = self._find_due_task()
                    if due_task:
                        await self._execute_task(due_task)
            except Exception as e:
                logger.error(f"Task scheduler error: {e}")

            await asyncio.sleep(SCHEDULER_INTERVAL)

    def _find_due_task(self) -> str | None:
        """Find the next task that is due to run."""
        now = _utc_now()

        for task_id, defn in TASK_DEFINITIONS.items():
            task = self.tasks[task_id]
            if task["status"] == "running":
                continue

            last_run = task["last_run"]

            # Interval-based schedule
            if "schedule_seconds" in defn:
                if last_run is None:
                    return task_id
                last_dt = datetime.fromisoformat(last_run)
                elapsed = (now - last_dt).total_seconds()
                if elapsed >= defn["schedule_seconds"]:
                    return task_id

            # Cron-based schedule: due once today's local slot has opened and
            # this task has not already run on that local date. A busy minute
            # still runs later the same day; a restart does not double-fire.
            if "schedule_cron_hour" in defn and cron_is_due(defn, now, last_run):
                return task_id

        return None

    def _update_next_run(self, task_id: str):
        """Calculate and store next_run for a task."""
        defn = TASK_DEFINITIONS[task_id]
        task = self.tasks[task_id]
        now = _utc_now()

        if "schedule_seconds" in defn:
            if task["last_run"]:
                last_dt = datetime.fromisoformat(task["last_run"])
                next_dt = _aware(last_dt) + timedelta(seconds=defn["schedule_seconds"])
            else:
                next_dt = now  # run immediately on first startup
            task["next_run"] = next_dt.isoformat()

        elif "schedule_cron_hour" in defn:
            task["next_run"] = cron_next(defn, now).isoformat()

    # ─── Execution Lifecycle ─────────────────────────────────

    async def trigger_task(self, task_id: str) -> dict[str, Any]:
        """Manually trigger a task. Returns immediately; task runs in background."""
        if task_id not in self.tasks:
            return {"error": f"Unknown task: {task_id}"}
        if self._running_task is not None:
            return {
                "error": f"Task '{self._running_task}' is already running",
                "queued": False,
            }

        asyncio.create_task(self._execute_task(task_id))
        return {"status": "triggered", "task_id": task_id}

    async def _execute_task(self, task_id: str):
        """Full lifecycle: start -> progress -> complete/fail -> persist."""
        task = self.tasks[task_id]
        self._running_task = task_id
        start_time = time.monotonic()
        started_at = datetime.now(timezone.utc).isoformat()

        # Mark as running
        task["status"] = "running"
        task["progress"] = 0
        task["current_step"] = "Starting..."

        await self.broadcast(
            "task_started",
            {
                "task_id": task_id,
                "name": task["name"],
                "timestamp": started_at,
            },
        )
        await self._broadcast_task_update()

        try:
            impl = self._implementations[task_id]
            result = await impl()

            # Tasks can return (summary, full_output) or just summary
            if isinstance(result, tuple):
                result_summary, full_output = result
            else:
                result_summary = result
                full_output = None

            elapsed_ms = round((time.monotonic() - start_time) * 1000, 1)
            finished_at = datetime.now(timezone.utc).isoformat()

            # Mark success
            task["status"] = "done"
            task["progress"] = 100
            task["current_step"] = "Complete"
            task["last_run"] = finished_at
            task["last_result"] = result_summary
            task["last_output"] = full_output
            task["last_duration_ms"] = elapsed_ms
            task["run_count"] += 1

            # Add to history
            task["run_history"].insert(
                0,
                {
                    "started_at": started_at,
                    "finished_at": finished_at,
                    "status": "done",
                    "duration_ms": elapsed_ms,
                    "summary": result_summary,
                },
            )
            task["run_history"] = task["run_history"][:MAX_RUN_HISTORY]

            await self.broadcast(
                "task_complete",
                {
                    "task_id": task_id,
                    "result_summary": result_summary,
                    "elapsed_ms": elapsed_ms,
                },
            )
            logger.info(f"Task '{task_id}' completed in {elapsed_ms}ms: {result_summary}")

        except Exception as e:
            elapsed_ms = round((time.monotonic() - start_time) * 1000, 1)
            finished_at = datetime.now(timezone.utc).isoformat()
            error_msg = str(e)[:200]

            task["status"] = "failed"
            task["progress"] = 0
            task["current_step"] = f"Error: {error_msg}"
            task["last_run"] = finished_at
            task["last_output"] = e.output if isinstance(e, TaskRunFailure) else None
            task["last_result"] = f"FAILED: {error_msg}"
            task["last_duration_ms"] = elapsed_ms
            task["fail_count"] += 1

            task["run_history"].insert(
                0,
                {
                    "started_at": started_at,
                    "finished_at": finished_at,
                    "status": "failed",
                    "duration_ms": elapsed_ms,
                    "summary": f"FAILED: {error_msg}",
                },
            )
            task["run_history"] = task["run_history"][:MAX_RUN_HISTORY]

            await self.broadcast(
                "task_failed",
                {
                    "task_id": task_id,
                    "error": error_msg,
                    "elapsed_ms": elapsed_ms,
                },
            )
            logger.error(f"Task '{task_id}' failed after {elapsed_ms}ms: {error_msg}")

        finally:
            self._running_task = None
            self._update_next_run(task_id)
            await self._broadcast_task_update()
            self.save_state()

    async def _progress(self, task_id: str, pct: int, step: str, message: str = ""):
        """Broadcast a progress update for a running task."""
        task = self.tasks[task_id]
        task["progress"] = pct
        task["current_step"] = step

        await self.broadcast(
            "task_progress",
            {
                "task_id": task_id,
                "progress_pct": pct,
                "step": step,
                "message": message,
            },
        )

    async def _broadcast_task_update(self):
        """Broadcast full snapshot of all tasks."""
        await self.broadcast("task_update", self.get_all_tasks())

    # ─── API Methods ─────────────────────────────────────────

    def get_all_tasks(self) -> list[dict[str, Any]]:
        """Return all tasks with current status.

        Built-in tasks have no pause switch, so ``enabled`` is always true; the
        Jobs view showed every one of them as "Disabled" while they ran because
        the field was missing. ``schedule`` says how a cron task fires (UTC).
        """
        rows = []
        for task_id, task in self.tasks.items():
            defn = TASK_DEFINITIONS[task_id]
            if "schedule_seconds" in defn:
                schedule = f"every {defn['schedule_seconds'] // 60} min"
            else:
                schedule = cron_label(defn)
            rows.append(
                {
                    **task,
                    "enabled": True,
                    "pausable": False,
                    "schedule": schedule,
                    "interval_seconds": defn.get("schedule_seconds", 86_400),
                    "last_status": (
                        task["run_history"][0]["status"] if task["run_history"] else None
                    ),
                }
            )
        return rows

    def get_history(self) -> list[dict[str, Any]]:
        """Return recent run history across all tasks."""
        all_runs = []
        for task_id, task in self.tasks.items():
            for run in task["run_history"]:
                all_runs.append({"task_id": task_id, "name": task["name"], **run})
        all_runs.sort(key=lambda r: r.get("started_at", ""), reverse=True)
        return all_runs[:30]

    # ─── Persistence ─────────────────────────────────────────

    def save_state(self):
        """Persist task state to JSON."""
        try:
            data = {
                "tasks": {},
                "extra": self._extra,
                "saved_at": datetime.now(timezone.utc).isoformat(),
            }
            for task_id, task in self.tasks.items():
                # Cap output at 3000 chars for persistence
                output = task.get("last_output")
                if output and len(output) > 3000:
                    output = output[:2997] + "..."
                data["tasks"][task_id] = {
                    "last_run": task["last_run"],
                    "last_result": task["last_result"],
                    "last_output": output,
                    "last_duration_ms": task["last_duration_ms"],
                    "run_count": task["run_count"],
                    "fail_count": task["fail_count"],
                    "run_history": task["run_history"],
                }
            TASK_DATA_FILE.write_text(json.dumps(data, indent=2, default=str))
        except Exception as e:
            logger.error(f"Failed to persist task data: {e}")

    def load_state(self):
        """Load persisted task state from JSON."""
        if not TASK_DATA_FILE.exists():
            logger.info("No task data file found — starting fresh")
            return

        try:
            data = json.loads(TASK_DATA_FILE.read_text())
            self._extra = data.get("extra", {})

            for task_id, saved in data.get("tasks", {}).items():
                if task_id in self.tasks:
                    task = self.tasks[task_id]
                    task["last_run"] = saved.get("last_run")
                    task["last_result"] = saved.get("last_result")
                    task["last_output"] = saved.get("last_output")
                    task["last_duration_ms"] = saved.get("last_duration_ms")
                    task["run_count"] = saved.get("run_count", 0)
                    task["fail_count"] = saved.get("fail_count", 0)
                    task["run_history"] = saved.get("run_history", [])

            total_runs = sum(t["run_count"] for t in self.tasks.values())
            logger.info(
                f"Loaded task state: {total_runs} total runs across {len(self.tasks)} tasks"
            )
        except Exception as e:
            logger.warning(f"Could not load task data: {e}")

    # ─── Shared Helpers ──────────────────────────────────────

    async def _aiia_request(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        """HTTP request to AIIA at port 8100."""
        url = f"{AIIA_BASE_URL}{path}"
        async with httpx.AsyncClient(timeout=timeout, headers=_AIIA_HEADERS) as client:
            if method == "GET":
                resp = await client.get(url)
            elif method == "POST":
                resp = await client.post(url, json=body or {})
            else:
                raise ValueError(f"Unsupported method: {method}")

            if resp.status_code != 200:
                raise RuntimeError(f"AIIA returned HTTP {resp.status_code}: {resp.text[:200]}")
            return resp.json()

    async def _generate_daily_brief(self, prompt: str) -> str:
        """Warm the local model, ask once, retry once on a generation timeout."""
        for retry in (False, True):
            try:
                result = await self._aiia_request(
                    "POST",
                    "/v1/aiia/ask",
                    daily_brief_ask_body(prompt, retry=retry),
                    timeout=DAILY_BRIEF_TIMEOUT_SECONDS,
                )
                brief = str(result.get("answer") or "").strip()
                if brief:
                    return brief
                raise RuntimeError("empty_answer")
            except Exception as exc:
                if retry or not is_generation_timeout(exc):
                    raise
                logger.warning(
                    "Daily Brief generation timed out; retrying with num_ctx=%s max_tokens=%s",
                    DAILY_BRIEF_RETRY_NUM_CTX,
                    DAILY_BRIEF_RETRY_MAX_TOKENS,
                )
        raise RuntimeError("Brief generation failed")  # pragma: no cover

    async def _task_project_pulse(self) -> str:
        """Fetch each project's backlog → roadmap stories → prioritized cards.

        Reads the project registry, ingests backlog items found under explicit
        headings (the git-discipline gate), upserts them as roadmap stories
        (deduped, tagged by project), then ranks the backlog into the RightNow
        cards. Recommends; never executes — Eric picks the work.
        """
        if not self.roadmap_store:
            return "Skipped — roadmap store not wired"

        await self._progress("project_pulse", 5, "Loading project registry")
        registry = _load_project_registry()
        projects = registry.get("projects", [])
        headings = registry.get("ingest_headings", _DEFAULT_HEADINGS)
        if not projects:
            return f"No projects in registry — edit {PROJECTS_REGISTRY}"

        new_count = 0
        dedup_count = 0
        touched: list[str] = []
        total = max(len(projects), 1)

        for i, proj in enumerate(projects):
            name = proj.get("name", "unknown")
            repo = os.path.expanduser(proj.get("repo", ""))
            await self._progress("project_pulse", 10 + int(60 * i / total), f"Scanning {name}")
            if not repo or not os.path.isdir(repo):
                continue

            # Momentum context only — we do NOT auto-close stories on fuzzy match.
            shipped = ""
            try:
                proc = await asyncio.create_subprocess_exec(
                    "git",
                    "-C",
                    repo,
                    "log",
                    "--oneline",
                    "-5",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                out, _ = await proc.communicate()
                shipped = out.decode(errors="replace").strip()
            except Exception:
                pass

            proj_new = 0
            for rel in proj.get("backlog_files", []):
                fp = os.path.join(repo, rel)
                if not os.path.isfile(fp):
                    continue
                try:
                    with open(fp, encoding="utf-8", errors="replace") as f:
                        text = f.read()
                except Exception:
                    continue
                for item in _parse_backlog_items(text, headings):
                    story = self.roadmap_store.create(
                        title=item[:120],
                        product=name,
                        description=_card_prompt(name, repo, rel, item, shipped),
                        source_type="project-pulse",
                        tags=["project-pulse"],
                        dedup=True,
                    )
                    if story.get("_deduped"):
                        dedup_count += 1
                    else:
                        new_count += 1
                        proj_new += 1
            if proj_new:
                touched.append(f"{name}+{proj_new}")

        # Rank the backlog. Cheap prerank first so the LLM scores the likely top of
        # the WHOLE backlog (not insertion order), then persist scores + suggested
        # priority back so the ranking is durable and drives the doc + cards.
        await self._progress("project_pulse", 78, "Prioritizing backlog")
        top: list[str] = []
        if self.story_prioritizer:
            try:
                candidates = _prerank(self.roadmap_store.list(status="backlog"))[:15]
                ranked = await self.story_prioritizer.prioritize_backlog(candidates, limit=15)
                for r in ranked:
                    self.roadmap_store.update(
                        r["id"],
                        priority=r.get("suggested_priority", r.get("priority", "P2")),
                        priority_score=r.get("priority_score", 0),
                        priority_reasoning=r.get("priority_reasoning", ""),
                    )
                top = [
                    f"{r.get('suggested_priority', r.get('priority', '?'))} "
                    f"{r.get('title', '')[:48]} [{r.get('product', '')}]"
                    for r in ranked[:3]
                ]
            except Exception as e:
                logger.warning("project_pulse prioritize failed: %s", e)

        # Source of truth: optionally regenerate each project's backlog doc FROM the
        # store. Opt-in per project (manage_backlog: true) so nothing is clobbered
        # until you approve the format. Never commits/pushes — you review the diff.
        await self._progress("project_pulse", 92, "Rendering managed docs")
        docs_written = 0
        all_stories = self.roadmap_store.list()
        for proj in projects:
            if not proj.get("manage_backlog"):
                continue
            repo = os.path.expanduser(proj.get("repo", ""))
            rel = proj.get("managed_file", "docs/BACKLOG.md")
            if not repo or not os.path.isdir(repo):
                continue
            try:
                doc = _render_backlog_doc(proj.get("name", ""), all_stories)
                fp = os.path.join(repo, rel)
                os.makedirs(os.path.dirname(fp), exist_ok=True)
                with open(fp, "w", encoding="utf-8") as f:
                    f.write(doc)
                docs_written += 1
            except Exception as e:
                logger.warning("project_pulse doc render failed for %s: %s", proj.get("name"), e)

        await self._progress("project_pulse", 100, "Complete")
        summary = f"{new_count} new / {dedup_count} existing across {len(touched)} project(s)"
        if touched:
            summary += " (" + ", ".join(touched) + ")"
        if docs_written:
            summary += f" · {docs_written} doc(s) managed"
        if top:
            summary += " · top: " + " | ".join(top)
        return summary

    async def _run_git(self, *args: str) -> str:
        """Run a git command asynchronously. Returns stdout."""
        proc = await asyncio.create_subprocess_exec(
            "git",
            *args,
            cwd=self.repo_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            error = stderr.decode().strip()
            raise RuntimeError(f"git {' '.join(args)} failed: {error}")
        return stdout.decode().strip()

    async def _verify_brain_health(self) -> tuple[bool, str]:
        """GET Brain /health on :8100. Does not restart any service."""
        try:
            await self._aiia_request("GET", "/health", timeout=10.0)
            return True, "ok"
        except Exception as e:
            return False, str(e)[:200]

    # ─── Insight Emission ─────────────────────────────────────

    async def _emit_insight(
        self,
        insight_type: str,
        severity: str,
        title: str,
        detail: str = "",
        source_task: str = "",
    ):
        """Emit a structured insight into _extra["insights"] and broadcast via WebSocket.

        Args:
            insight_type: "shipped", "security", "quality", "memory", "metric", "learning"
            severity: "info", "warn", "error", "success"
            title: Short headline
            detail: Extended description
            source_task: Which task generated this
        """
        insight = {
            "type": insight_type,
            "severity": severity,
            "title": title,
            "detail": detail,
            "source_task": source_task,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        insights = self._extra.setdefault("insights", [])
        insights.insert(0, insight)
        # Cap at MAX_INSIGHTS
        self._extra["insights"] = insights[:MAX_INSIGHTS]

        # Broadcast to connected dashboards
        await self.broadcast("new_insight", insight)

    async def _run_command(self, *args: str, timeout: float = 30.0) -> str:
        """Run an arbitrary command asynchronously. Returns stdout."""
        proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=self.repo_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            raise RuntimeError(f"Command timed out after {timeout}s: {' '.join(args)}")
        if proc.returncode != 0:
            error = stderr.decode().strip()
            raise RuntimeError(f"{' '.join(args)} failed: {error}")
        return stdout.decode().strip()

    # ─── Task Implementations ────────────────────────────────

    async def _task_health_journal(self) -> str:
        """Snapshot monitor health into AIIA memory."""
        await self._progress("health_journal", 10, "Reading monitor state")

        snapshot = self.monitor_state.get_full_snapshot()
        services = {
            sid: svc
            for sid, svc in snapshot.get("services", {}).items()
            if is_configured_monitor_service(svc)
        }

        await self._progress("health_journal", 30, "Formatting health snapshot")

        # Build a compact health string
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
        parts = []
        for sid, svc in services.items():
            status = svc.get("status", "unknown")
            rt = svc.get("response_time_ms")
            rt_str = f" ({rt}ms)" if rt is not None else ""
            parts.append(f"{svc.get('name', sid)} {status}{rt_str}")

        health_text = f"Health snapshot {now}: " + ", ".join(parts)

        await self._progress("health_journal", 60, "Storing in AIIA memory")

        await self._aiia_request(
            "POST",
            "/v1/aiia/remember",
            {
                "fact": health_text,
                "category": "project",
                "source": "task:health_journal",
            },
        )

        # Emit insight if any service is degraded/offline
        offline = [
            svc.get("name", sid)
            for sid, svc in services.items()
            if svc.get("status") in {"offline", "degraded"}
        ]
        if offline:
            await self._emit_insight(
                "quality",
                "warn",
                f"{len(offline)} service(s) not healthy: {', '.join(offline)}",
                source_task="health_journal",
            )
        elif services and all(svc.get("status") == "online" for svc in services.values()):
            await self._emit_insight(
                "metric",
                "success",
                f"All {len(services)} configured services healthy",
                source_task="health_journal",
            )

        await self._progress("health_journal", 100, "Complete")
        return f"Stored health snapshot: {len(services)} services checked"

    async def _task_repo_sync(self) -> str:
        """Fetch origin, optionally pull, re-index files at HEAD into ChromaDB.

        Default is fetch-only and never moves HEAD. Set AIIA_REPO_SYNC_PULL=1 to
        fast-forward origin/main after a dirty/ff check and a /health verify.
        Failed verify flags the run failed; this task does not restart Brain.
        """
        await self._progress("repo_sync", 5, "Getting current HEAD")
        head_before = await self._run_git("rev-parse", "HEAD")
        last_indexed = self._extra.get("last_commit_sha")

        await self._progress("repo_sync", 10, "Fetching origin")
        fetch_note = "fetched origin"
        try:
            await self._run_git("fetch", "origin")
        except RuntimeError as e:
            fetch_note = f"fetch failed: {e}"
            logger.warning("repo_sync: %s", fetch_note)

        origin_sha = None
        behind: int | None = None
        try:
            origin_sha = await self._run_git("rev-parse", "origin/main")
            behind = int(
                (await self._run_git("rev-list", "--count", "HEAD..origin/main")).strip() or "0"
            )
        except (RuntimeError, ValueError) as e:
            logger.warning("repo_sync: could not compare HEAD to origin/main: %s", e)

        pull_enabled = repo_sync_pull_enabled()
        verify_result: str | None = None

        if pull_enabled:
            await self._progress("repo_sync", 15, "Checking working tree before pull")
            dirty = await self._run_git("status", "--porcelain", "--untracked-files=no")
            if dirty.strip():
                raise TaskRunFailure(
                    f"Pull refused: tracked changes (HEAD {head_before[:8]})",
                    dirty,
                )
            await self._progress("repo_sync", 18, "Pulling origin/main --ff-only")
            try:
                await self._run_git("pull", "--ff-only", "origin", "main")
            except RuntimeError as e:
                raise TaskRunFailure(
                    f"Pull refused: cannot fast-forward origin/main (HEAD {head_before[:8]})",
                    str(e),
                ) from e

            head_after = await self._run_git("rev-parse", "HEAD")
            await self._progress("repo_sync", 22, "Verifying Brain /health")
            verify_ok, verify_detail = await self._verify_brain_health()
            verify_result = "ok" if verify_ok else f"failed ({verify_detail})"
            if not verify_ok:
                raise TaskRunFailure(
                    f"Post-pull verify failed: {head_before[:8]}→{head_after[:8]}; "
                    f"/health {verify_result}",
                    f"old_sha={head_before}\nnew_sha={head_after}\nverify={verify_result}",
                )
            try:
                origin_sha = await self._run_git("rev-parse", "origin/main")
                behind = int(
                    (await self._run_git("rev-list", "--count", "HEAD..origin/main")).strip() or "0"
                )
            except (RuntimeError, ValueError):
                pass
        else:
            await self._progress("repo_sync", 18, "Fetch-only — leaving HEAD in place")
            head_after = await self._run_git("rev-parse", "HEAD")
            if head_after != head_before:
                raise TaskRunFailure(
                    f"Fetch-only moved HEAD {head_before[:8]}→{head_after[:8]} — aborting",
                    f"old_sha={head_before}\nnew_sha={head_after}",
                )

        await self._progress("repo_sync", 25, "Detecting changed files at HEAD")
        index_msg = await self._index_changed_at_head(last_indexed, head_after)
        return format_repo_sync_summary(
            pull_enabled=pull_enabled,
            head_before=head_before,
            head_after=head_after,
            origin_sha=origin_sha,
            behind=behind,
            fetch_note=fetch_note,
            verify_result=verify_result,
            index_msg=index_msg,
        )

    async def _task_self_deploy(self) -> str:
        """Opt-in Mini fast-forward. Off unless AIIA_SELF_DEPLOY=1. Never a hub poller."""
        await self._progress("self_deploy", 5, "Checking deploy flag")
        log_path = self_deploy.default_log_path()

        def ingest_attempt(attempt: self_deploy.Attempt) -> None:
            if not self.studio_sources:
                return
            inbox = self.studio_sources["inbox"]()
            inbox.ingest(
                text=self_deploy.format_studio_text(attempt),
                source_key=f"self_deploy:{attempt.at}:{attempt.status}:{attempt.sha or 'none'}",
                source=self_deploy.INGEST_SOURCE,
                project="aiia",
            )

        def emit_blocker(attempt: self_deploy.Attempt) -> None:
            title = self_deploy.format_attempt_line(attempt)
            if self.action_queue:
                self.action_queue.create_action(
                    "review",
                    "warn",
                    title,
                    description=attempt.reason,
                    source_task="self_deploy",
                )

        def spawn(payload: dict) -> None:
            script = self_deploy.write_supervisor_script(log_path.parent / "supervise.py")
            pending = log_path.parent / "pending.json"
            pending.parent.mkdir(parents=True, exist_ok=True)
            pending.write_text(json.dumps(payload), encoding="utf-8")
            self_deploy.spawn_detached_supervisor(sys.executable, script, pending)

        hooks = self_deploy.DeployHooks(
            ingest=ingest_attempt,
            emit_blocker=emit_blocker,
            spawn_supervisor=spawn,
        )
        await self._progress("self_deploy", 20, "Fetching origin and checking the tree")
        result = await asyncio.to_thread(
            self_deploy.run_cycle,
            self.repo_path,
            log_path=log_path,
            hooks=hooks,
        )
        if result.attempt and result.attempt.status in {"blocked", "rolled_back"}:
            await self._emit_insight(
                "quality",
                "warn",
                self_deploy.format_attempt_line(result.attempt),
                result.attempt.reason,
                source_task="self_deploy",
            )
            raise TaskRunFailure(result.summary, result.attempt.reason)
        if result.attempt and result.attempt.status in {"deployed", "dry_run"}:
            await self._emit_insight(
                "shipped",
                "info",
                self_deploy.format_attempt_line(result.attempt),
                result.attempt.reason,
                source_task="self_deploy",
            )
        await self._progress("self_deploy", 100, "Complete")
        return result.summary

    async def _index_changed_at_head(self, last_sha: str | None, head_sha: str) -> str:
        """Re-index files that changed between the stored SHA and current HEAD.

        Uses the checkout at HEAD only — never origin/main. The stored SHA is
        the last indexed HEAD, not a report of this run's HEAD movement.
        """
        if last_sha and last_sha != head_sha:
            # Validate last_sha still exists in this repo — a stale SHA carried
            # over from a different repo/checkout makes the diff fail forever.
            try:
                await self._run_git("cat-file", "-e", f"{last_sha}^{{commit}}")
            except RuntimeError:
                logger.warning("repo_sync: stored SHA %s not in repo — re-baselining", last_sha[:8])
                self._extra["last_commit_sha"] = head_sha
                await self._progress("repo_sync", 100, "Complete")
                return f"Re-baselined to {head_sha[:8]} (discarded stale SHA). No files indexed."
            diff_output = await self._run_git("diff", "--name-only", f"{last_sha}..{head_sha}")
            changed_files = [f for f in diff_output.strip().split("\n") if f]
        elif last_sha is None:
            self._extra["last_commit_sha"] = head_sha
            await self._progress("repo_sync", 100, "Complete")
            return f"First run — stored baseline SHA {head_sha[:8]}. No files indexed."
        else:
            self._extra["last_commit_sha"] = head_sha
            await self._progress("repo_sync", 100, "Complete")
            return "No new commits at HEAD to index"

        await self._progress("repo_sync", 30, f"Filtering {len(changed_files)} changed files")

        indexable = []
        for rel_path in changed_files:
            full_path = os.path.join(self.repo_path, rel_path)
            if os.path.exists(full_path) and _should_index(full_path):
                indexable.append(rel_path)

        if not indexable:
            self._extra["last_commit_sha"] = head_sha
            await self._progress("repo_sync", 100, "Complete")
            return f"{last_sha[:8]}..{head_sha[:8]}: {len(changed_files)} changed files, none indexable"

        await self._progress("repo_sync", 40, f"Indexing {len(indexable)} files")

        indexed_count = 0
        total_chunks = 0
        for i, rel_path in enumerate(indexable):
            pct = 40 + int((i / len(indexable)) * 50)  # 40-90%
            await self._progress("repo_sync", pct, f"Indexing {rel_path}")

            full_path = os.path.join(self.repo_path, rel_path)
            try:
                text = Path(full_path).read_text(encoding="utf-8", errors="replace")
                if not text.strip():
                    continue

                doc_type = _detect_doc_type(rel_path)
                chunks = _chunk_text(text, rel_path)

                for chunk in chunks:
                    await self._aiia_request(
                        "POST",
                        "/v1/aiia/ingest",
                        {
                            "text": chunk["text"],
                            "source": rel_path,
                            "doc_type": doc_type,
                            "metadata": {
                                "chunk_index": chunk["chunk_index"],
                                "synced_from": head_sha[:8],
                            },
                        },
                    )
                    total_chunks += 1

                indexed_count += 1
            except Exception as e:
                logger.warning(f"Failed to index {rel_path}: {e}")

        self._extra["last_commit_sha"] = head_sha
        await self._progress("repo_sync", 100, "Complete")

        range_str = f"{last_sha[:8]}..{head_sha[:8]}"
        if indexed_count > 0:
            await self._emit_insight(
                "shipped",
                "info",
                f"Indexed {indexed_count} files ({total_chunks} chunks) at HEAD {range_str}",
                source_task="repo_sync",
            )

        return f"re-indexed {indexed_count} files ({total_chunks} chunks) at {range_str}"

    async def _task_memory_digest(self) -> str:
        """AIIA reviews her own memories for duplicates and conflicts."""
        await self._progress("memory_digest", 5, "Loading memories from AIIA")

        memories_data = await self._aiia_request("GET", "/v1/aiia/memory?limit=200")
        memories = memories_data.get("memories", [])

        if not memories:
            await self._progress("memory_digest", 100, "Complete")
            return "No memories to review"

        await self._progress("memory_digest", 15, f"Grouping {len(memories)} memories by category")

        # Group by category
        by_category: dict[str, list] = {}
        for mem in memories:
            cat = mem.get("category", "uncategorized")
            by_category.setdefault(cat, []).append(mem)

        await self._progress("memory_digest", 20, f"Found {len(by_category)} categories")

        # Review categories with enough entries to have potential duplicates
        findings = []
        categories_reviewed = 0
        reviewable = {cat: mems for cat, mems in by_category.items() if len(mems) > 3}

        for i, (cat, mems) in enumerate(reviewable.items()):
            pct = 20 + int((i / max(len(reviewable), 1)) * 50)  # 20-70%
            await self._progress("memory_digest", pct, f"Reviewing '{cat}' ({len(mems)} entries)")

            # Build prompt with memory contents
            memory_list = "\n".join(
                f"  [{j + 1}] {m.get('fact', '')[:200]}" for j, m in enumerate(mems)
            )

            prompt = (
                f"Review these {len(mems)} memories in the '{cat}' category. "
                f"Identify any duplicates, contradictions, or outdated entries. "
                f"Respond with a brief JSON object: "
                f'{{"duplicates": ["description..."], "contradictions": ["description..."], "outdated": ["description..."], "clean": true/false}}\n\n'
                f"Memories:\n{memory_list}"
            )

            try:
                result = await self._aiia_request(
                    "POST",
                    "/v1/aiia/ask",
                    {
                        "question": prompt,
                        "context": f"You are reviewing your own memories for quality. Category: {cat}",
                        "n_results": 0,
                    },
                    timeout=60.0,
                )

                answer = result.get("answer", "")
                findings.append(f"[{cat}] {answer[:300]}")
                categories_reviewed += 1
            except Exception as e:
                logger.warning(f"Memory digest review failed for '{cat}': {e}")
                findings.append(f"[{cat}] Review failed: {str(e)[:100]}")

        await self._progress("memory_digest", 75, "Storing digest findings")

        # Store findings as a memory — only if we got actual results, not errors
        successful_findings = [f for f in findings if "failed:" not in f.lower()]
        if successful_findings and categories_reviewed > 0:
            digest_text = (
                f"Memory Digest {datetime.now(timezone.utc).strftime('%Y-%m-%d')}: "
                f"Reviewed {categories_reviewed} categories ({len(memories)} total memories). "
                + " | ".join(successful_findings)
            )
            # Truncate if too long
            if len(digest_text) > 2000:
                digest_text = digest_text[:1997] + "..."

            await self._aiia_request(
                "POST",
                "/v1/aiia/remember",
                {
                    "fact": digest_text,
                    "category": "meta",
                    "source": "task:memory_digest",
                },
            )

        await self._emit_insight(
            "memory",
            "info",
            f"Memory digest: reviewed {categories_reviewed} categories ({len(memories)} memories)",
            detail="; ".join(findings[:3]) if findings else "",
            source_task="memory_digest",
        )

        await self._progress("memory_digest", 100, "Complete")
        return f"Reviewed {categories_reviewed} categories, {len(memories)} memories total"

    async def _task_daily_brief(self) -> str:
        """Generate a daily summary: git activity, health trends, KB growth."""
        await self._progress("daily_brief", 5, "Gathering git activity")

        # Per-product commit report via daily_report.py
        report = None
        recent_commits = []
        try:
            report = generate_report(repo_dir=self.repo_path)
            # Flatten commit list for counting
            for product_data in report.get("products", {}).values():
                recent_commits.extend(product_data.get("commits", []))
        except Exception as e:
            logger.warning("generate_report() failed, falling back to git log: %s", e)

        # Fallback: raw git log if report generation failed
        if report is None:
            try:
                git_log = await self._run_git("log", "--oneline", "--since=24 hours ago")
                recent_commits = [line for line in git_log.strip().split("\n") if line]
            except Exception:
                recent_commits = []

        await self._progress("daily_brief", 15, "Reading health trends")

        # Health snapshot from monitor. Opt-in probes left unset are skipped,
        # not listed as offline — otherwise the model tells Eric to recover them.
        snapshot = self.monitor_state.get_full_snapshot()
        health_section, health_failures = format_brief_platform_health(snapshot.get("services", {}))

        await self._progress("daily_brief", 25, "Checking AIIA knowledge stats")

        # KB stats
        try:
            aiia_status = await self._aiia_request("GET", "/v1/aiia/status", timeout=10.0)
            knowledge = aiia_status.get("knowledge", {})
            kb_docs = knowledge.get("knowledge_docs", 0)
            memory_info = aiia_status.get("memory", {})
            total_memories = memory_info.get("total_memories", 0)
            model = aiia_status.get("model", "unknown")
        except Exception:
            kb_docs = 0
            total_memories = 0
            model = "unreachable"

        # Compare with yesterday's stats
        yesterday_stats = self._extra.get("daily_brief_stats", {})
        kb_delta = kb_docs - yesterday_stats.get("kb_docs", kb_docs)
        mem_delta = total_memories - yesterday_stats.get("total_memories", total_memories)

        await self._progress("daily_brief", 35, "Loading recent memories")

        # Recent memories
        try:
            mem_data = await self._aiia_request("GET", "/v1/aiia/memory?limit=20", timeout=10.0)
            recent_memories = mem_data.get("memories", [])
        except Exception:
            recent_memories = []

        await self._progress("daily_brief", 40, "Checking token usage")

        # Token usage from Command Center
        token_section = "  No token data available"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get("http://localhost:8200/api/tokens/today")
                if resp.status_code == 200:
                    tdata = resp.json()
                    total_tokens = tdata.get("total_tokens", 0)
                    total_cost = tdata.get("total_cost", 0)
                    total_requests = tdata.get("total_requests", 0)
                    providers = tdata.get("by_provider", {})
                    parts = []
                    for prov, stats in providers.items():
                        cost = "FREE" if prov == "local" else f"${stats.get('cost', 0):.4f}"
                        parts.append(f"{prov}: {stats.get('tokens', 0)} tokens ({cost})")
                    token_section = (
                        f"  Total: {total_tokens} tokens, ${total_cost:.4f}, {total_requests} requests\n  "
                        + "\n  ".join(parts)
                    )
        except Exception:
            pass

        await self._progress("daily_brief", 43, "Checking WIP items")

        # WIP items
        wip_section = "  No WIP items"
        try:
            wip_data = await self._aiia_request(
                "GET", "/v1/aiia/memory?category=wip&limit=10", timeout=10.0
            )
            wip_items = wip_data.get("memories", [])
            if wip_items:
                wip_section = "\n".join(f"  - {w.get('fact', '')[:120]}" for w in wip_items[:5])
        except Exception:
            pass

        await self._progress("daily_brief", 43, "Loading project priorities")

        # Project priorities from AIIA memories
        priorities_section = "  No priority data"
        try:
            pri_data = await self._aiia_request(
                "GET", "/v1/aiia/memory?category=project&limit=20", timeout=10.0
            )
            pri_items = pri_data.get("memories", [])
            # Filter for priority/deadline/workstream keywords
            priority_keywords = {
                "priority",
                "workstream",
                "deadline",
                "client",
                "revenue",
                "launch",
                "milestone",
                "blocker",
            }
            relevant = [
                m
                for m in pri_items
                if any(kw in m.get("fact", "").lower() for kw in priority_keywords)
            ]
            if relevant:
                priorities_section = "\n".join(
                    f"  - {m.get('fact', '')[:150]}" for m in relevant[:8]
                )
        except Exception:
            pass

        await self._progress("daily_brief", 45, "Generating brief with AIIA")

        # Build per-product commits section from report data
        if report and report.get("products"):
            summary = report["summary"]
            commits_lines = [
                f"  Total: {summary['total_commits']} commits, "
                f"{summary['total_files_changed']} files, "
                f"+{summary['total_additions']}/-{summary['total_deletions']}"
            ]
            for product, pdata in report["products"].items():
                commits_lines.append(
                    f"\n  [{product}] — {pdata['commit_count']} commits, "
                    f"+{pdata['total_additions']}/-{pdata['total_deletions']}"
                )
                for c in pdata["commits"][:5]:
                    commits_lines.append(f"    {c['type']:8s} {c['hash']} {c['subject'][:70]}")
            # Syntax errors from report
            sx = report.get("syntax_errors", {})
            if sx.get("total_errors", 0) > 0:
                commits_lines.append(f"\n  SYNTAX ERRORS: {sx['total_errors']} errors found")
            commits_section = "\n".join(commits_lines)
        elif recent_commits:
            # Fallback: flat list from raw git log
            commits_section = "\n".join(f"  - {c}" for c in recent_commits[:15])
        else:
            commits_section = "  No commits in last 24h"

        memory_section = "\n".join(
            f"  - [{m.get('category', '?')}] {m.get('fact', '')[:100]}"
            for m in recent_memories[:10]
        )

        commits_section = commits_section[:6000]
        health_section = health_section[:2000]
        token_section = token_section[:1000]
        failure_note = ", ".join(health_failures) if health_failures else "none"

        prompt = f"""Generate a morning briefing for the development team lead. Use at most 500 words and exactly 4 sections:

## 1. Shipped Code (by product)
Summarize what was built yesterday, grouped by product. Highlight notable features, fixes, and patterns.

## 2. Priority Recommendations
Based on WIP items, project priorities, and what shipped — what should the team focus on today? Consider: client deadlines, revenue impact, security items, unfinished work.

## 3. Platform Health
Report configured services only. Treat skipped / not_configured probes as absent — they are opt-in and were not run. Do not call them offline. Do not tell anyone to recover them. Only list real failures (offline or degraded configured services). If real failures is "none", say the configured platform is healthy.

## 4. Key Numbers
Token usage, KB growth, one-liners. Keep this tight.

Data:

SHIPPED CODE (by product, last 24h):
{commits_section}

PLATFORM HEALTH:
{health_section}

TOKEN USAGE:
{token_section}

KB STATS: {kb_docs} docs ({"+" if kb_delta >= 0 else ""}{kb_delta}), {total_memories} memories ({"+" if mem_delta >= 0 else ""}{mem_delta}), model: {model}

WORK IN PROGRESS:
{wip_section}

PROJECT PRIORITIES:
{priorities_section}

RECENT MEMORIES:
{memory_section}"""

        generation_unavailable = False
        try:
            brief = await self._generate_daily_brief(prompt)
        except Exception as e:
            # httpx timeouts stringify to "", which hid every failure for weeks.
            reason = f"{type(e).__name__}: {str(e)[:160]}".rstrip(": ")
            logger.warning("Daily Brief generation unavailable; writing partial brief (%s)", reason)
            brief = partial_daily_brief(
                reason=reason,
                commits_section=commits_section,
                health_section=health_section,
                token_section=token_section,
                wip_section=wip_section,
                priorities_section=priorities_section,
                kb_docs=kb_docs,
                kb_delta=kb_delta,
                total_memories=total_memories,
                mem_delta=mem_delta,
                model=model,
            )
            generation_unavailable = True

        await self._progress("daily_brief", 80, "Storing brief")

        # Store as memory. A partial brief still has gathered evidence; a bare
        # failure line would feed every Local-memory agent's fingerprint.
        brief_summary = brief[:500] if len(brief) > 500 else brief
        marker = "PARTIAL Daily Brief" if generation_unavailable else "Daily Brief"
        await self._aiia_request(
            "POST",
            "/v1/aiia/remember",
            {
                "fact": (
                    f"{marker} {datetime.now(timezone.utc).strftime('%Y-%m-%d')}: {brief_summary}"
                ),
                "category": "project",
                "source": "task:daily_brief",
            },
        )

        # End session
        try:
            session_id = f"daily-brief-{datetime.now(timezone.utc).strftime('%Y%m%d')}"
            health_summary = (
                f"failures: {failure_note}" if health_failures else "configured services reporting"
            )
            prefix = "Partial Daily Brief" if generation_unavailable else "Daily Brief"
            await self._aiia_request(
                "POST",
                "/v1/aiia/session-end",
                {
                    "session_id": session_id,
                    "summary": (
                        f"{prefix}: {len(recent_commits)} commits, {kb_docs} KB docs, "
                        f"{health_summary}"
                    ),
                },
            )
        except Exception:
            pass  # session-end is optional

        await self._emit_insight(
            "metric",
            "info",
            f"Daily brief: {len(recent_commits)} commits, {kb_docs} KB docs, {total_memories} memories",
            source_task="daily_brief",
        )

        await self._progress("daily_brief", 95, "Saving stats for tomorrow")

        # Store stats for delta comparison tomorrow
        self._extra["daily_brief_stats"] = {
            "kb_docs": kb_docs,
            "total_memories": total_memories,
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        }

        await self._progress("daily_brief", 100, "Complete")
        if generation_unavailable:
            summary = (
                f"Partial brief (generation unavailable): {len(recent_commits)} commits, "
                f"{kb_docs} KB docs, {total_memories} memories"
            )
        else:
            summary = (
                f"Brief generated: {len(recent_commits)} commits, "
                f"{kb_docs} KB docs, {total_memories} memories"
            )
        return (summary, brief)

    # ─── Continuous Tasks ────────────────────────────────────

    async def _task_code_health(self) -> str:
        """Lint, syntax check, track TODOs and code quality trends."""
        await self._progress("code_health", 5, "Scanning Python files")

        repo = Path(self.repo_path)
        py_files = []
        for root, dirs, files in os.walk(repo):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for f in files:
                if f.endswith(".py"):
                    py_files.append(os.path.join(root, f))

        await self._progress("code_health", 15, f"Checking {len(py_files)} Python files")

        # Syntax check
        syntax_errors = []
        for i, filepath in enumerate(py_files):
            if i % 50 == 0:
                pct = 15 + int((i / max(len(py_files), 1)) * 40)
                await self._progress("code_health", pct, f"Syntax checking ({i}/{len(py_files)})")
            try:
                proc = await asyncio.create_subprocess_exec(
                    "python3",
                    "-m",
                    "py_compile",
                    filepath,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                _, stderr = await proc.communicate()
                if proc.returncode != 0:
                    rel = os.path.relpath(filepath, self.repo_path)
                    syntax_errors.append(f"{rel}: {stderr.decode().strip()[:100]}")
            except Exception:
                pass

        await self._progress("code_health", 60, "Counting TODOs and FIXMEs")

        # Count TODOs, FIXMEs, HACKs
        todo_count = 0
        fixme_count = 0
        hack_count = 0
        bare_excepts = 0
        todo_samples = []

        for filepath in py_files:
            try:
                text = Path(filepath).read_text(encoding="utf-8", errors="replace")
                rel = os.path.relpath(filepath, self.repo_path)
                for line_num, line in enumerate(text.split("\n"), 1):
                    if "TODO" in line:
                        todo_count += 1
                        if len(todo_samples) < 5:
                            todo_samples.append(f"{rel}:{line_num} {line.strip()[:80]}")
                    if "FIXME" in line:
                        fixme_count += 1
                    if "HACK" in line:
                        hack_count += 1
                    if "except:" in line and "except:  #" not in line:
                        bare_excepts += 1
            except Exception:
                pass

        await self._progress("code_health", 85, "Building report")

        # Build report
        lines = [
            f"Code Health Scan {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%MZ')}",
            f"Files scanned: {len(py_files)}",
            f"Syntax errors: {len(syntax_errors)}",
            f"TODOs: {todo_count} | FIXMEs: {fixme_count} | HACKs: {hack_count}",
            f"Bare excepts: {bare_excepts}",
        ]
        if syntax_errors:
            lines.append("")
            lines.append("SYNTAX ERRORS:")
            lines.extend(f"  {e}" for e in syntax_errors[:10])
        if todo_samples:
            lines.append("")
            lines.append("SAMPLE TODOs:")
            lines.extend(f"  {t}" for t in todo_samples)

        report = "\n".join(lines)

        # Track trends in _extra
        trends = self._extra.setdefault("code_health_trends", [])
        trends.append(
            {
                "date": datetime.now(timezone.utc).isoformat(),
                "files": len(py_files),
                "syntax_errors": len(syntax_errors),
                "todos": todo_count,
                "fixmes": fixme_count,
                "bare_excepts": bare_excepts,
            }
        )
        # Keep last 20 data points
        self._extra["code_health_trends"] = trends[-20:]

        # Emit insights on quality changes
        if len(trends) >= 2:
            prev = trends[-2]
            todo_delta = todo_count - prev.get("todos", todo_count)
            if todo_delta > 3:
                await self._emit_insight(
                    "quality",
                    "warn",
                    f"TODOs increased by {todo_delta} (now {todo_count})",
                    source_task="code_health",
                )
            err_delta = len(syntax_errors) - prev.get("syntax_errors", 0)
            if err_delta > 0:
                await self._emit_insight(
                    "quality",
                    "error",
                    f"{len(syntax_errors)} syntax errors (+{err_delta} since last scan)",
                    source_task="code_health",
                )
        if len(syntax_errors) == 0:
            await self._emit_insight(
                "quality",
                "success",
                f"Code health: {len(py_files)} files, 0 syntax errors, {todo_count} TODOs",
                source_task="code_health",
            )

        # Create action items for syntax errors
        if self.action_queue and syntax_errors:
            for err in syntax_errors[:5]:
                # Parse "relative/path.py: error message"
                parts = err.split(":", 1)
                filepath = parts[0].strip() if parts else err
                error_detail = parts[1].strip() if len(parts) > 1 else err
                self.action_queue.create_action(
                    action_type="lint_fix",
                    severity="error",
                    title=f"SyntaxError in {filepath}",
                    description=error_detail,
                    proposed_fix=f"Fix the syntax error in {filepath}",
                    source_task="code_health",
                    files_affected=[filepath],
                )
            await self.broadcast(
                "new_action",
                {"count": len(syntax_errors), "source": "code_health"},
            )

        # Store summary in AIIA
        await self._aiia_request(
            "POST",
            "/v1/aiia/remember",
            {
                "fact": f"Code health {datetime.now(timezone.utc).strftime('%Y-%m-%d')}: {len(py_files)} files, {len(syntax_errors)} syntax errors, {todo_count} TODOs, {fixme_count} FIXMEs, {bare_excepts} bare excepts",
                "category": "project",
                "source": "task:code_health",
            },
        )

        await self._progress("code_health", 100, "Complete")
        summary = f"{len(py_files)} files, {len(syntax_errors)} errors, {todo_count} TODOs"
        return (summary, report)

    async def _task_learning_loop(self) -> str:
        """Review recent code changes, extract patterns and decisions into AIIA memory."""
        await self._progress("learning_loop", 5, "Getting recent git activity")

        # Get commits since last learning run
        last_learned_sha = self._extra.get("last_learned_sha")
        current_sha = await self._run_git("rev-parse", "HEAD")

        if last_learned_sha == current_sha:
            await self._progress("learning_loop", 100, "Complete")
            return "No new commits to learn from"

        await self._progress("learning_loop", 15, "Reading recent diffs")

        # Get diff — either from last learned SHA or last 12 hours
        try:
            if last_learned_sha:
                # Check if SHA still exists (might have been force-pushed)
                try:
                    await self._run_git("cat-file", "-t", last_learned_sha)
                    diff = await self._run_git("diff", "--stat", f"{last_learned_sha}..HEAD")
                    log = await self._run_git("log", "--oneline", f"{last_learned_sha}..HEAD")
                    diff_detail = await self._run_git(
                        "diff",
                        f"{last_learned_sha}..HEAD",
                        "--",
                        "*.py",
                        "*.yaml",
                        "*.md",
                    )
                except RuntimeError:
                    diff = await self._run_git("diff", "--stat", "HEAD~5..HEAD")
                    log = await self._run_git("log", "--oneline", "-5")
                    diff_detail = await self._run_git(
                        "diff", "HEAD~5..HEAD", "--", "*.py", "*.yaml", "*.md"
                    )
            else:
                diff = await self._run_git("diff", "--stat", "HEAD~5..HEAD")
                log = await self._run_git("log", "--oneline", "-5")
                diff_detail = await self._run_git(
                    "diff", "HEAD~5..HEAD", "--", "*.py", "*.yaml", "*.md"
                )
        except Exception:
            await self._progress("learning_loop", 100, "Complete")
            return "Could not read git history"

        commits = [line for line in log.strip().split("\n") if line]
        if not commits:
            self._extra["last_learned_sha"] = current_sha
            await self._progress("learning_loop", 100, "Complete")
            return "No commits to learn from"

        await self._progress("learning_loop", 30, f"Analyzing {len(commits)} commits")

        # Truncate diff to avoid overwhelming the LLM
        if len(diff_detail) > 6000:
            diff_detail = diff_detail[:6000] + "\n... (truncated)"

        prompt = f"""Review these recent code changes and extract learnings for the team.

COMMITS:
{log}

CHANGE SUMMARY:
{diff}

DIFF (key files):
{diff_detail}

Based on these changes, identify:
1. DECISIONS: What architectural or design decisions were made?
2. PATTERNS: What coding patterns or conventions were followed?
3. LESSONS: What could be improved or what risks should we watch?

Be specific and reference actual file names. Keep each point to 1-2 sentences."""

        await self._progress("learning_loop", 50, "AIIA analyzing changes")

        try:
            result = await self._aiia_request(
                "POST",
                "/v1/aiia/ask",
                {
                    "question": prompt,
                    "context": "You are AIIA, reviewing code changes to learn and grow smarter. Extract concrete, actionable insights.",
                    "n_results": 3,
                },
                timeout=90.0,
            )
            analysis = result.get("answer", "Analysis failed")
        except Exception as e:
            analysis = f"Analysis failed: {str(e)[:200]}"

        await self._progress("learning_loop", 75, "Storing learnings")

        # Store as structured memories — only if analysis succeeded
        if analysis and not analysis.startswith("Analysis failed"):
            await self._aiia_request(
                "POST",
                "/v1/aiia/remember",
                {
                    "fact": f"Learning Loop {datetime.now(timezone.utc).strftime('%Y-%m-%d')}: Reviewed {len(commits)} commits. {analysis[:500]}",
                    "category": "patterns",
                    "source": "task:learning_loop",
                },
            )

        # Create review actions if AIIA detected risks or issues
        if self.action_queue and analysis:
            lower = analysis.lower()
            risk_keywords = [
                "risk",
                "concern",
                "issue",
                "problem",
                "bug",
                "vulnerability",
                "breaking",
                "deprecated",
            ]
            if any(kw in lower for kw in risk_keywords):
                self.action_queue.create_action(
                    action_type="review",
                    severity="info",
                    title=f"Code review: {len(commits)} recent commits",
                    description=analysis[:500],
                    source_task="learning_loop",
                )
                await self.broadcast(
                    "new_action",
                    {"count": 1, "source": "learning_loop"},
                )

        self._extra["last_learned_sha"] = current_sha

        await self._progress("learning_loop", 100, "Complete")
        summary = f"Analyzed {len(commits)} commits, extracted learnings"
        return (summary, analysis)

    async def _task_daily_digest(self) -> tuple[str, str]:
        """One product-status digest from records, delivered once per day."""
        if not self.studio_sources:
            raise RuntimeError("Digest sources are not wired; nothing to report from")
        await self._progress("daily_digest", 10, "Reading agents and work")
        zone = cron_zone(TASK_DEFINITIONS["daily_digest"])
        date = datetime.now(timezone.utc).astimezone(zone).date().isoformat()
        agents = list(self.studio_sources["agents"]())
        assignments = list(self.studio_sources["assignments"]())
        run_counts = dict(self.studio_sources["run_counts"]())
        inbox = self.studio_sources["inbox"]()
        await self._progress("daily_digest", 40, "Reading loops, inbox, and repos")
        loops = daily_digest.load_loops()
        inbox_counts: dict[str, int] = {}
        inbox_items: list[dict] = []
        for source in (*LOCAL_PROPOSAL_SOURCES, "slack"):
            if source in {"digest", self_deploy.INGEST_SOURCE}:
                continue
            page = inbox.list(status="unreviewed", source=source, attention="needs_you")
            inbox_items.extend(page.get("ideas") or [])
            total = page.get("total") or 0
            if total:
                inbox_counts[source] = total
        repo_result = await asyncio.to_thread(
            daily_digest.collect_digest, source_timeout=DAILY_DIGEST_SOURCE_TIMEOUT_SECONDS
        )
        deploy_attempts = self_deploy.load_attempts(self_deploy.default_log_path())
        tasks = [t for t in self.get_all_tasks() if t["task_id"] != "daily_digest"]
        shared = {
            "date": date,
            "agents": agents,
            "assignments": assignments,
            "loops": loops,
            "tasks": tasks,
            "inbox_counts": inbox_counts,
            "repo_evidence": repo_result.evidence,
            "inbox_items": inbox_items,
            "customer_evidence": repo_result.customer_evidence,
            "self_deploy_attempts": deploy_attempts,
        }
        body = daily_digest.build_digest(run_counts=run_counts, **shared)
        await self._progress("daily_digest", 70, "Delivering")
        key = daily_digest.digest_key(date)
        idea, created = inbox.ingest(text=body, source_key=key, source="digest", project="aiia")
        delivery = "slack not configured"
        if slack_memory_posts.configured():
            lead_lines = await lead_digest.load_lines()
            slack_body = daily_digest.format_slack_digest(
                run_counts=run_counts, lead_lines=lead_lines, **shared
            )
            queued = inbox.queue_post(
                memory_id=key,
                idea_id=idea["id"],
                channel_id=slack_memory_posts.channel_id(),
                body=slack_body,
            )
            delivery = "slack post queued" if queued else "slack post already queued"
        await self._progress("daily_digest", 100, "Complete")
        summary = (
            f"Digest {date}: {len(agents)} agents, {len(loops)} loops; "
            f"inbox row {'new' if created else 'existing'}; {delivery}"
        )
        return (summary, body)

    async def _task_test_runner(self) -> str:
        """Run test suite and track pass/fail trends."""
        await self._progress("test_runner", 5, "Discovering test files")

        repo = Path(self.repo_path)

        # Count test files for the trend line, but let pytest and conftest.py
        # decide what to collect. Passing every path explicitly bypassed the
        # conftest ignore list, so one stale module aborted collection and the
        # task reported "0 passed, 1 errors" on every run.
        test_files = []
        for root, dirs, files in os.walk(repo / TEST_ROOT):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for f in files:
                if f.startswith("test_") and f.endswith(".py") or f.endswith("_test.py"):
                    test_files.append(os.path.join(root, f))

        if not test_files:
            await self._progress("test_runner", 100, "Complete")
            return "No test files found"

        await self._progress("test_runner", 20, f"Running {len(test_files)} test files")

        passed = 0
        failed = 0
        errors = 0
        output_lines = []
        interrupted = False

        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                os.environ.get("AIIA_TEST_PYTHON") or sys.executable,
                "-m",
                "pytest",
                "--tb=short",
                "-q",
                "-p",
                "no:cacheprovider",
                "-p",
                "asyncio",
                "--strict-config",
                TEST_ROOT,
                cwd=self.repo_path,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=TEST_RUNNER_TIMEOUT)
            output = stdout.decode(errors="replace")
            output_lines = output.strip().split("\n")
            passed, failed, errors = parse_pytest_summary(output_lines)
            interrupted = any(
                line.startswith("!!!") or "Interrupted:" in line for line in output_lines
            )
            if proc.returncode not in (0, 1):
                # 2 = interrupted, 3 = internal error, 4 = usage error, 5 = nothing collected
                errors = max(errors, 1)
                interrupted = True
        except asyncio.TimeoutError:
            if proc is not None:
                proc.kill()
                await proc.communicate()
            output_lines = [f"Tests timed out after {TEST_RUNNER_TIMEOUT}s"]
            errors = 1
            interrupted = True
        except Exception as e:
            output_lines = [f"Test runner error: {type(e).__name__}: {str(e)[:200]}"]
            errors = 1
            interrupted = True

        if interrupted or (passed == 0 and failed == 0):
            # No test ran. That is a runner failure, not a quality signal; raise
            # so the task's fail_count moves and the first ERROR line is visible.
            detail = next(
                (line for line in output_lines if "ERROR" in line or "error" in line.lower()),
                output_lines[-1] if output_lines else "no output",
            )
            raise TaskRunFailure(
                f"Test suite did not complete: {detail[:200]}", "\n".join(output_lines[-30:])
            )

        await self._progress("test_runner", 85, "Recording results")

        report = "\n".join(output_lines[-30:])  # Last 30 lines

        # Track trends
        trends = self._extra.setdefault("test_trends", [])
        trends.append(
            {
                "date": datetime.now(timezone.utc).isoformat(),
                "passed": passed,
                "failed": failed,
                "errors": errors,
                "test_files": len(test_files),
            }
        )
        self._extra["test_trends"] = trends[-20:]

        # Emit test insights
        if failed > 0 or errors > 0:
            await self._emit_insight(
                "quality",
                "warn",
                f"Tests: {failed} failures, {errors} errors across {len(test_files)} files",
                source_task="test_runner",
            )
            # Create action items for test failures
            if self.action_queue:
                # Extract failing test names from output
                fail_lines = [l for l in output_lines if "FAILED" in l or "ERROR" in l]
                if fail_lines:
                    for line in fail_lines[:5]:
                        self.action_queue.create_action(
                            action_type="test_fix",
                            severity="warn",
                            title=f"Test failure: {line[:80]}",
                            description="\n".join(output_lines[-15:]),
                            source_task="test_runner",
                        )
                else:
                    self.action_queue.create_action(
                        action_type="test_fix",
                        severity="warn",
                        title=f"{failed} test failures, {errors} errors",
                        description="\n".join(output_lines[-20:]),
                        source_task="test_runner",
                    )
                await self.broadcast(
                    "new_action",
                    {"count": failed + errors, "source": "test_runner"},
                )
        elif passed > 0 and proc.returncode == 0:
            await self._emit_insight(
                "quality",
                "success",
                f"All {passed} tests passing across {len(test_files)} files",
                source_task="test_runner",
            )

        if failed or errors or proc.returncode != 0:
            raise TaskRunFailure(f"{passed} passed, {failed} failed, {errors} errors", report)

        # Store in AIIA
        status_word = (
            "all passing" if failed == 0 and errors == 0 else f"{failed} failures, {errors} errors"
        )
        await self._aiia_request(
            "POST",
            "/v1/aiia/remember",
            {
                "fact": f"Test run {datetime.now(timezone.utc).strftime('%Y-%m-%d')}: {passed} passed, {failed} failed, {errors} errors across {len(test_files)} test files — {status_word}",
                "category": "project",
                "source": "task:test_runner",
            },
        )

        await self._progress("test_runner", 100, "Complete")
        summary = f"{passed} passed, {failed} failed, {errors} errors"
        return (summary, report)

    async def _task_weekly_default_status(self) -> str:
        """Generate a DefaultApp client delivery report for the last 7 days."""
        await self._progress("weekly_default_status", 5, "Getting DefaultApp commits (7 days)")

        # 1. DefaultApp-specific commits
        try:
            default_log = await self._run_git(
                "log",
                "--oneline",
                "--since=7 days ago",
                "--",
                "products/default-app/",
            )
            default_commits = [l for l in default_log.strip().split("\n") if l]
        except Exception:
            default_commits = []

        await self._progress("weekly_default_status", 15, "Getting platform commits")

        # 2. Platform commits that affect DefaultApp infra
        try:
            platform_log = await self._run_git(
                "log",
                "--oneline",
                "--since=7 days ago",
                "--",
                "local_brain/",
            )
            platform_commits = [l for l in platform_log.strip().split("\n") if l]
        except Exception:
            platform_commits = []

        await self._progress("weekly_default_status", 25, "Parsing commit stats")

        # Parse commit types
        features, fixes, chores, other = [], [], [], []
        for c in default_commits:
            subject = c.split(" ", 1)[1] if " " in c else c
            lower = subject.lower()
            if lower.startswith("feat"):
                features.append(subject)
            elif lower.startswith("fix"):
                fixes.append(subject)
            elif lower.startswith("chore") or lower.startswith("refactor"):
                chores.append(subject)
            else:
                other.append(subject)

        # File change count
        try:
            numstat = await self._run_git(
                "log",
                "--numstat",
                "--since=7 days ago",
                "--format=",
                "--",
                "products/default-app/",
            )
            additions, deletions, files_changed = 0, 0, set()
            for line in numstat.strip().split("\n"):
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) == 3:
                    try:
                        additions += int(parts[0]) if parts[0] != "-" else 0
                        deletions += int(parts[1]) if parts[1] != "-" else 0
                        files_changed.add(parts[2])
                    except ValueError:
                        pass
        except Exception:
            additions, deletions, files_changed = 0, 0, set()

        await self._progress("weekly_default_status", 35, "Getting AIIA KB stats")

        # 4. AIIA knowledge stats
        try:
            aiia_status = await self._aiia_request("GET", "/v1/aiia/status", timeout=10.0)
            kb_docs = aiia_status.get("knowledge", {}).get("knowledge_docs", 0)
            total_memories = aiia_status.get("memory", {}).get("total_memories", 0)
        except Exception:
            kb_docs, total_memories = 0, 0

        await self._progress("weekly_default_status", 45, "Building report data")

        # 5. Build structured data
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        report_data = {
            "report_date": today,
            "period": "7 days",
            "product": "default-app",
            "client": "DefaultApp",
            "default_commits": len(default_commits),
            "platform_commits": len(platform_commits),
            "features": features,
            "fixes": fixes,
            "chores": chores,
            "other": other,
            "files_changed": len(files_changed),
            "additions": additions,
            "deletions": deletions,
            "kb_docs": kb_docs,
            "total_memories": total_memories,
        }

        await self._progress("weekly_default_status", 60, "AIIA generating client summary")

        # 6. Ask AIIA to generate client-facing summary
        # Keep prompt compact — strip commit prefixes, limit to 8 per category
        def _clean(subjects, limit=8):
            cleaned = []
            for s in subjects[:limit]:
                # Strip conventional commit prefix (feat(...): / fix: etc)
                s = s.split(":", 1)[-1].strip() if ":" in s else s
                # Remove special chars that might cause encoding issues
                s = s.replace("%", " percent").replace("\u2014", "-")
                cleaned.append(s[:80])
            return cleaned

        feat_list = _clean(features)
        fix_list = _clean(fixes)

        prompt = (
            f"Weekly status report for DefaultApp (App Analyst), 7 days ending {today}. "
            f"Features shipped ({len(features)}): {'; '.join(feat_list)}. "
            f"Bug fixes ({len(fixes)}): {'; '.join(fix_list)}. "
            f"Also {len(chores)} maintenance and {len(platform_commits)} platform commits. "
            f"Metrics: {len(files_changed)} files changed, {additions} lines added, {deletions} removed. "
            f"Write a professional report: Executive Summary (2 sentences), "
            f"Features Shipped (bullets), Bug Fixes (bullets), Metrics (one line)."
        )

        try:
            result = await self._aiia_request(
                "POST",
                "/v1/aiia/ask",
                {
                    "question": prompt,
                    "context": "Generate a weekly client delivery report. Be concise and professional.",
                    "n_results": 1,
                },
                timeout=180.0,
            )
            report_text = result.get("answer", "Report generation failed.")
        except Exception as e:
            report_text = f"Report generation failed: {str(e)[:200]}"

        await self._progress("weekly_default_status", 80, "Saving report")

        # 7. Save report JSON
        reports_dir = Path(os.path.expanduser("~/.aiia/eq_data/weekly_reports"))
        reports_dir.mkdir(parents=True, exist_ok=True)
        report_data["generated_at"] = datetime.now(timezone.utc).isoformat()
        report_data["report_text"] = report_text

        report_path = reports_dir / f"{today}.json"
        report_path.write_text(json.dumps(report_data, indent=2))

        await self._progress("weekly_default_status", 90, "Storing in AIIA memory")

        # 8. Store summary in AIIA memory
        brief = report_text[:500] if len(report_text) > 500 else report_text
        await self._aiia_request(
            "POST",
            "/v1/aiia/remember",
            {
                "fact": f"DefaultApp Weekly Status {today}: {len(default_commits)} commits ({len(features)} features, {len(fixes)} fixes), +{additions}/-{deletions} lines, {len(files_changed)} files. {brief}",
                "category": "project",
                "source": "task:weekly_default_status",
            },
        )

        await self._emit_insight(
            "shipped",
            "info",
            f"DefaultApp weekly: {len(features)} features, {len(fixes)} fixes, +{additions}/-{deletions} lines",
            source_task="weekly_default_status",
        )

        # Track in _extra for delta comparison
        self._extra["weekly_default_last"] = {
            "date": today,
            "commits": len(default_commits),
            "features": len(features),
            "fixes": len(fixes),
        }

        await self._progress("weekly_default_status", 100, "Complete")
        summary = f"{len(default_commits)} commits ({len(features)} feat, {len(fixes)} fix), +{additions}/-{deletions} lines"
        return (summary, report_text)

    async def _task_cross_tenant_analytics(self) -> str:
        """Aggregate conversation patterns across tenants from PostgreSQL (read-only)."""
        db_url = os.getenv("CROSS_TENANT_DB_URL")
        if not db_url:
            await self._progress("cross_tenant_analytics", 100, "Complete")
            return "Skipped — CROSS_TENANT_DB_URL not configured"

        await self._progress("cross_tenant_analytics", 10, "Connecting to database")

        try:
            import asyncpg
        except ImportError:
            await self._progress("cross_tenant_analytics", 100, "Complete")
            return "Skipped — asyncpg not installed"

        try:
            conn = await asyncpg.connect(db_url)
        except Exception as e:
            await self._progress("cross_tenant_analytics", 100, "Complete")
            return f"DB connection failed: {str(e)[:100]}"

        try:
            await self._progress("cross_tenant_analytics", 20, "Querying conversation stats")

            # Total conversations per tenant (last 7 days)
            rows = await conn.fetch("""
                SELECT tenant_id, COUNT(*) as conv_count,
                       COUNT(DISTINCT user_id) as user_count
                FROM conversations
                WHERE created_at > NOW() - INTERVAL '7 days'
                GROUP BY tenant_id
                ORDER BY conv_count DESC
            """)

            await self._progress("cross_tenant_analytics", 40, "Querying message volume")

            # Message volume per tenant
            msg_rows = await conn.fetch("""
                SELECT c.tenant_id, COUNT(m.id) as msg_count
                FROM messages m
                JOIN conversations c ON m.conversation_id = c.id
                WHERE m.created_at > NOW() - INTERVAL '7 days'
                GROUP BY c.tenant_id
                ORDER BY msg_count DESC
            """)

            await self._progress("cross_tenant_analytics", 60, "Building analytics")

            # Build analytics summary
            tenant_stats = {}
            for row in rows:
                tid = row["tenant_id"]
                tenant_stats[tid] = {
                    "conversations": row["conv_count"],
                    "users": row["user_count"],
                    "messages": 0,
                }
            for row in msg_rows:
                tid = row["tenant_id"]
                if tid in tenant_stats:
                    tenant_stats[tid]["messages"] = row["msg_count"]

            await self._progress("cross_tenant_analytics", 70, "Asking AIIA for insights")

            # Build summary text
            stats_text = "\n".join(
                f"  {tid}: {s['conversations']} conversations, {s['users']} users, {s['messages']} messages"
                for tid, s in tenant_stats.items()
            )

            # Ask AIIA for insights
            prompt = (
                f"Cross-tenant analytics for the past 7 days:\n{stats_text}\n\n"
                "Identify patterns: Which tenants are most active? Any anomalies? "
                "Suggest optimizations. Keep it to 3-4 sentences."
            )

            try:
                result = await self._aiia_request(
                    "POST",
                    "/v1/aiia/ask",
                    {
                        "question": prompt,
                        "context": "You are analyzing cross-tenant usage patterns for the AIIA platform.",
                        "n_results": 2,
                    },
                    timeout=60.0,
                )
                insights = result.get("answer", "No insights generated")
            except Exception:
                insights = "AIIA analysis unavailable"

            await self._progress("cross_tenant_analytics", 85, "Storing in memory")

            # Store in AIIA memory
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            total_convs = sum(s["conversations"] for s in tenant_stats.values())
            total_msgs = sum(s["messages"] for s in tenant_stats.values())

            await self._aiia_request(
                "POST",
                "/v1/aiia/remember",
                {
                    "fact": (
                        f"Cross-tenant analytics {today}: {len(tenant_stats)} tenants, "
                        f"{total_convs} conversations, {total_msgs} messages (7d). {insights[:300]}"
                    ),
                    "category": "project",
                    "source": "task:cross_tenant_analytics",
                },
            )

            await self._progress("cross_tenant_analytics", 100, "Complete")
            summary = f"{len(tenant_stats)} tenants, {total_convs} conversations, {total_msgs} messages (7d)"
            return (summary, f"Stats:\n{stats_text}\n\nInsights:\n{insights}")

        finally:
            await conn.close()

    async def _task_security_scan(self) -> str:
        """Check Dependabot alerts, CI status, dependency vulnerabilities via gh CLI."""
        await self._progress("security_scan", 5, "Checking Dependabot alerts")

        # 1. Dependabot alerts
        alerts_by_severity = {"critical": 0, "high": 0, "medium": 0, "low": 0}
        total_open = 0
        alert_details = []

        try:
            alerts_json = await self._run_command(
                "gh",
                "api",
                "repos/ericlovo/AIIA/dependabot/alerts",
                "--jq",
                '[.[] | select(.state=="open") | {severity: .security_advisory.severity, package: .dependency.package.name, summary: .security_advisory.summary}]',
                timeout=20.0,
            )
            if alerts_json.strip():
                alerts = json.loads(alerts_json)
                total_open = len(alerts)
                for alert in alerts:
                    sev = (alert.get("severity") or "unknown").lower()
                    if sev in alerts_by_severity:
                        alerts_by_severity[sev] += 1
                    pkg = alert.get("package", "?")
                    summary = alert.get("summary", "")[:80]
                    alert_details.append(f"{sev}: {pkg} — {summary}")
        except Exception as e:
            logger.warning(f"Dependabot check failed: {e}")

        await self._progress("security_scan", 30, "Checking CI status")

        # 2. Recent CI runs
        ci_runs = []
        try:
            runs_json = await self._run_command(
                "gh",
                "api",
                "repos/ericlovo/AIIA/actions/runs?per_page=5",
                "--jq",
                "[.workflow_runs[:5] | .[] | {status: .status, conclusion: .conclusion, name: .name, created_at: .created_at}]",
                timeout=20.0,
            )
            if runs_json.strip():
                ci_runs = json.loads(runs_json)
        except Exception as e:
            logger.warning(f"CI status check failed: {e}")

        await self._progress("security_scan", 55, "Building security snapshot")

        # 3. Build security snapshot
        ci_passing = all(
            r.get("conclusion") == "success" for r in ci_runs if r.get("status") == "completed"
        )
        ci_status = "passing" if ci_passing and ci_runs else "unknown"

        snapshot = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dependabot": {
                "total_open": total_open,
                "by_severity": alerts_by_severity,
                "details": alert_details[:10],
            },
            "ci": {
                "status": ci_status,
                "recent_runs": ci_runs,
            },
        }

        self._extra["security_snapshot"] = snapshot

        # Track trends
        trends = self._extra.setdefault("security_trends", [])
        trends.append(
            {
                "date": datetime.now(timezone.utc).isoformat(),
                "open_alerts": total_open,
                "critical": alerts_by_severity["critical"],
                "high": alerts_by_severity["high"],
                "ci_passing": ci_passing,
            }
        )
        self._extra["security_trends"] = trends[-20:]

        await self._progress("security_scan", 75, "Emitting insights")

        # 4. Emit insights
        if total_open > 0:
            severity_parts = []
            for sev in ["critical", "high", "medium", "low"]:
                count = alerts_by_severity[sev]
                if count > 0:
                    severity_parts.append(f"{count} {sev}")
            await self._emit_insight(
                "security",
                "warn" if alerts_by_severity["critical"] == 0 else "error",
                f"{total_open} Dependabot alerts open ({', '.join(severity_parts)})",
                detail="\n".join(alert_details[:5]),
                source_task="security_scan",
            )
            # Create action items for critical/high CVEs
            if self.action_queue:
                for detail in alert_details:
                    detail_sev = detail.split(":")[0].strip().lower()
                    if detail_sev in ("critical", "high"):
                        self.action_queue.create_action(
                            action_type="security_fix",
                            severity="error" if detail_sev == "critical" else "warn",
                            title=f"Dependabot: {detail[:80]}",
                            description=detail,
                            source_task="security_scan",
                        )
                await self.broadcast(
                    "new_action",
                    {
                        "count": alerts_by_severity["critical"] + alerts_by_severity["high"],
                        "source": "security_scan",
                    },
                )
        else:
            await self._emit_insight(
                "security",
                "success",
                "No open Dependabot alerts",
                source_task="security_scan",
            )

        if ci_runs:
            await self._emit_insight(
                "security",
                "success" if ci_passing else "warn",
                f"CI {ci_status}" + (" (last 5 runs)" if ci_passing else ""),
                source_task="security_scan",
            )

        await self._progress("security_scan", 90, "Storing in AIIA memory")

        # 5. Store in AIIA
        await self._aiia_request(
            "POST",
            "/v1/aiia/remember",
            {
                "fact": f"Security scan {datetime.now(timezone.utc).strftime('%Y-%m-%d')}: {total_open} Dependabot alerts (critical={alerts_by_severity['critical']}, high={alerts_by_severity['high']}), CI {ci_status}",
                "category": "project",
                "source": "task:security_scan",
            },
        )

        await self._progress("security_scan", 100, "Complete")

        report_lines = [
            f"Security Scan {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%MZ')}",
            f"Dependabot: {total_open} open alerts",
            f"  Critical: {alerts_by_severity['critical']}",
            f"  High: {alerts_by_severity['high']}",
            f"  Medium: {alerts_by_severity['medium']}",
            f"  Low: {alerts_by_severity['low']}",
            f"CI Status: {ci_status}",
        ]
        if alert_details:
            report_lines.append("")
            report_lines.append("Open Alerts:")
            report_lines.extend(f"  {d}" for d in alert_details[:10])
        if ci_runs:
            report_lines.append("")
            report_lines.append("Recent CI Runs:")
            for run in ci_runs:
                report_lines.append(
                    f"  {run.get('name', '?')}: {run.get('conclusion', run.get('status', '?'))}"
                )

        report = "\n".join(report_lines)
        summary = f"{total_open} alerts ({alerts_by_severity['critical']}C/{alerts_by_severity['high']}H), CI {ci_status}"
        return (summary, report)

    async def _task_ci_monitor(self) -> str:
        """Poll GitHub Actions for recent CI failures, create action items."""
        await self._progress("ci_monitor", 10, "Polling GitHub Actions")

        ci_runs = []
        try:
            runs_json = await self._run_command(
                "gh",
                "api",
                "repos/ericlovo/AIIA/actions/runs?per_page=3",
                "--jq",
                "[.workflow_runs[:3] | .[] | {id: .id, status: .status, conclusion: .conclusion, name: .name, created_at: .created_at, html_url: .html_url, head_branch: .head_branch}]",
                timeout=20.0,
            )
            if runs_json.strip():
                ci_runs = json.loads(runs_json)
        except Exception as e:
            logger.warning(f"CI monitor check failed: {e}")
            await self._progress("ci_monitor", 100, "Complete")
            return f"CI check failed: {str(e)[:100]}"

        await self._progress("ci_monitor", 50, f"Checking {len(ci_runs)} runs")

        if not ci_runs:
            await self._progress("ci_monitor", 100, "Complete")
            return "No CI runs found"

        failed_runs = [
            r
            for r in ci_runs
            if r.get("status") == "completed" and r.get("conclusion") == "failure"
        ]

        await self._progress("ci_monitor", 70, "Processing results")

        if failed_runs and self.action_queue:
            # Check how long failures have been happening
            ci_fail_history = self._extra.get("ci_fail_history", {})
            now = datetime.now(timezone.utc)

            for run in failed_runs:
                run_name = run.get("name", "unknown")
                branch = run.get("head_branch", "?")
                run_url = run.get("html_url", "")

                # Track when we first saw this workflow failing
                fail_key = f"{run_name}:{branch}"
                if fail_key not in ci_fail_history:
                    ci_fail_history[fail_key] = now.isoformat()

                # Check if failing > 24h -> escalate to critical
                first_fail = datetime.fromisoformat(ci_fail_history[fail_key])
                if first_fail.tzinfo is None:
                    first_fail = first_fail.replace(tzinfo=timezone.utc)
                hours_failing = (now - first_fail).total_seconds() / 3600
                severity = "error" if hours_failing > 24 else "warn"

                self.action_queue.create_action(
                    action_type="ci_fix",
                    severity=severity,
                    title=f"CI failing: {run_name} on {branch}",
                    description=f"GitHub Actions workflow '{run_name}' failed on branch '{branch}'. "
                    + (f"Failing for {hours_failing:.0f}h. " if hours_failing > 1 else "")
                    + (f"URL: {run_url}" if run_url else ""),
                    source_task="ci_monitor",
                )

            self._extra["ci_fail_history"] = ci_fail_history
            await self.broadcast(
                "new_action",
                {"count": len(failed_runs), "source": "ci_monitor"},
            )
        elif not failed_runs:
            # Clear fail history for passing workflows
            ci_fail_history = self._extra.get("ci_fail_history", {})
            passing_names = {
                f"{r.get('name', '')}:{r.get('head_branch', '')}"
                for r in ci_runs
                if r.get("conclusion") == "success"
            }
            for key in list(ci_fail_history.keys()):
                if key in passing_names:
                    del ci_fail_history[key]
            self._extra["ci_fail_history"] = ci_fail_history

        # Emit insight
        if failed_runs:
            names = [r.get("name", "?") for r in failed_runs]
            await self._emit_insight(
                "quality",
                "warn",
                f"CI: {len(failed_runs)} failing ({', '.join(names)})",
                source_task="ci_monitor",
            )
        else:
            await self._emit_insight(
                "quality",
                "success",
                f"CI: all {len(ci_runs)} recent runs passing",
                source_task="ci_monitor",
            )

        await self._progress("ci_monitor", 100, "Complete")
        passing = len(ci_runs) - len(failed_runs)
        summary = f"{passing} passing, {len(failed_runs)} failing"
        return summary
