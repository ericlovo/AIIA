"""The daily digest: product lines, then customers, then decisions, then a footer.

Spec item 2 of the Studio build-out: "surface one line per day: what moved,
what's stuck." The digest is the only thing the loops should put in front of a
person every day; everything else they file is a proposal that waits for a
decision. Delivery reuses the memory-post outbox, so it reaches the allowlisted
Slack channel when that is configured and is otherwise one inbox row.

Product lines reuse the repo, CI, and Mindmoor drift collectors — not a
second scheduled task. Reads reuse repository_tools (no git fetch, no new egress).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, wait
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlsplit
from zoneinfo import ZoneInfo

from local_brain.command_center import attention
from local_brain.command_center import repository_tools as repos
from local_brain.command_center.deployment_verification import verified_receipt

MAX_BODY = 2_800
SLACK_BODY_MAX = 3_000
LEAD_LIMIT = 3
LEAD_BUDGET = 1_795
SLACK_VISIBLE_MAX = 12
VERDICT_CHARS = 80
NOTE_CHARS = 90
DIGEST_LINE_MAX = 200
PRODUCT_LINE_MAX = 220
FOOTER_LINE_MAX = 220
DECISION_LIMIT = 5
DECISION_CHARS = 90
TITLE_CHARS = 36
SHIPPED_WINDOW = timedelta(hours=24)
SLACK_STALE_AFTER = timedelta(days=3)
SOURCE_TIMEOUT_SECONDS = 5.0
MORNING_NOTE_TTL_SECONDS = 300.0
DATA_UNAVAILABLE = "data_unavailable"
# Lower urgency is shown first. Gates (merge, undraft, spend, promote, legal)
# outrank reviews; blockers outrank in-progress noise.
U_GATE = 0
U_TEST = 4
U_CONFLICT = 8
U_DECIDE = 10
U_FAIL = 12
U_UNBLOCK = 14
U_REVIEW = 20
U_DRIFT = 24
U_PAUSED = 28
U_MOVING = 40
U_EARLIER = 45
U_DELIVERY = 60
_ACTION_VERB = re.compile(
    r"^(review|verify|check|decide|approve|merge|inspect|choose|confirm|recover)\b",
    re.I,
)
_FAILED_NODE = re.compile(
    r"^(?:FAILED|ERROR)(?: \[\d+\])? (\S+)|(\S+) (?:FAILED|ERROR)\b",
    re.M,
)
_COVERAGE_HINTS = {
    DATA_UNAVAILABLE: "read timed out — retry from Studio",
    "github_api_unavailable": "GitHub could not be read — check gh auth or a token",
    "github_api_unexpected_shape": "GitHub returned an unexpected response",
    "github_origin_missing": "checkout has no GitHub origin",
    "git_head_failed": "local git could not be read",
    "git_behind_main_failed": "could not compare to main",
    "git_recent_commits_failed": "could not read recent commits",
}
PREFERRED_REPOS = ("aiia", "mindmoor", "sanction", "proxy-ai", "morrow", "mia")
PR_LIST_LIMIT = 20
PR_DETAIL_CAP = 8
CI_RUN_LIMIT = 10
MAIN_REF_CANDIDATES = ("origin/main", "main", "origin/master", "master")
PRODUCTION_REF_CANDIDATES = ("origin/production", "production")
ALUMNI_EXACT_CANDIDATES = ("origin/alumni", "alumni")
ALUMNI_PREFIXES = ("origin/release/alumni", "release/alumni")
PRODUCTS_ENV = "AIIA_DIGEST_PRODUCTS"
DEPENDABOT_AUTHORS = frozenset({"dependabot[bot]", "dependabot"})
HOLD_LABELS = frozenset({"hold"})
SUPERSEDED_LABELS = frozenset({"superseded"})
CODEX_HEAD_PREFIX = "codex/"
DEPENDABOT_HEAD_PREFIX = "dependabot/"
INBOX_STALE = timedelta(hours=72)
INBOX_STALE_HINTS = ("next best action", "confirm shipped")
STALE_STORY_PREFIX = "stale story:"
_PR_MENTION = re.compile(
    r"(?:(?P<slug>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)\s*)?#(?P<num>\d+)"
    r"|(?P<label>AIIA|MIA|Mindmoor|Sanction|Morrow)\s+#(?P<named>\d+)",
    re.IGNORECASE,
)

# Fallback when the checked-in map is missing. GitHub slugs for Sanction / MIA
# live only in config/digest_products.json so this module stays sanitizer-clean.
FALLBACK_PRODUCTS: tuple[dict[str, Any], ...] = (
    {
        "id": "aiia",
        "name": "AIIA",
        "github": "ericlovo/AIIA",
        "mount": "aiia",
        "holds": [47, 52],
    },
    {
        "id": "mindmoor",
        "name": "Mindmoor",
        "github": "tonybangert/mindmoor",
        "mount": "mindmoor",
        "drift": ["production", "alumni"],
    },
    {"id": "sanction", "name": "Sanction", "github": "", "mount": "sanction", "asks": False},
    {"id": "mia", "name": "MIA", "github": "", "mount": "mia", "holds": [42]},
    {"id": "morrow", "name": "Morrow", "github": "", "mount": "morrow"},
)

FALLBACK_CUSTOMERS: tuple[dict[str, Any], ...] = (
    {
        "id": "trs",
        "code": "TRS",
        "name": "That's Right Sweetie",
        "label": "That's Right Sweetie (TRS)",
        "products": ["mindmoor"],
        "tenant": "trs",
        "branch": "trs",
        "excluded_from_releases": True,
    },
    {
        "id": "alumni-nations",
        "code": "AN",
        "name": "Alumni Nations",
        "products": ["mindmoor"],
        "agents": ["Alumni Nations Research Scout"],
        "drift": ["alumni"],
        "phase": {"name": "Phase 1", "start": "2026-10-15", "end": "2027-01-12"},
    },
    {
        "id": "smart-medical",
        "code": "SM",
        "name": "Smart Medical",
        "kind": "consulting",
        "no_repo": True,
        "status_note": "",
    },
)

GitRead = Callable[..., str | None]
GitHubApi = Callable[[str], Any]


@dataclass(frozen=True)
class DigestProduct:
    id: str
    name: str
    github: str = ""
    mount: str = ""
    drift: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    holds: tuple[int, ...] = ()
    asks: bool = True

    def tokens(self) -> set[str]:
        values = [self.id, self.name, self.mount, self.github, *self.aliases]
        if self.github and "/" in self.github:
            values.append(self.github.rsplit("/", 1)[-1])
        return {value.strip().lower() for value in values if str(value).strip()}


@dataclass(frozen=True)
class DigestPhase:
    name: str = "Phase 1"
    start: str = ""
    end: str = ""


@dataclass(frozen=True)
class DigestCustomer:
    id: str
    name: str
    code: str = ""
    products: tuple[str, ...] = ()
    agents: tuple[str, ...] = ()
    suites: tuple[str, ...] = ()
    namespaces: tuple[str, ...] = ()
    drift: tuple[str, ...] = ()
    branch: str = ""
    tenant: str = ""
    vercel_project: str = ""
    deploy: str = ""
    excluded_from_releases: bool = False
    phase: DigestPhase | None = None
    label_override: str = ""
    consulting: bool = False
    no_repo: bool = False
    status_note: str = ""

    def tokens(self) -> set[str]:
        values = [self.id, self.name, self.code, *self.agents]
        return {value.strip().lower() for value in values if str(value).strip()}

    def mapped(self) -> bool:
        return bool(
            self.consulting
            or self.no_repo
            or self.products
            or self.agents
            or self.suites
            or self.namespaces
            or self.branch
            or self.tenant
            or self.drift
        )

    def label(self) -> str:
        return self.label_override.strip() or self.name


@dataclass
class CustomerEvidence:
    customer_id: str
    behind_main: int | None = None
    ref_found: bool = False
    comparison: DriftSignal | None = None


@dataclass
class DriftSignal:
    repo_id: str
    ref: str
    behind_main: int
    base_ref: str = ""
    head_ref: str = ""
    github: str = ""


@dataclass
class PullSignal:
    number: int
    title: str
    draft: bool = False
    mergeable: bool | None = None
    mergeable_state: str = ""
    checks: str = ""
    sha: str = ""
    merged: bool = False
    author: str = ""
    head_ref: str = ""
    labels: tuple[str, ...] = ()
    updated_at: str = ""
    created_at: str = ""
    review_requested: bool = False


@dataclass
class RepoEvidence:
    repo_id: str
    mounted: bool
    complete: bool
    open_prs: int | None = None
    failing_ci: int | None = None
    merge_conflicts: int | None = None
    behind_main: int | None = None
    recent_commits: int | None = None
    drift: list[DriftSignal] = field(default_factory=list)
    failures: tuple[str, ...] = ()
    moved: list[str] = field(default_factory=list)
    stuck: list[str] = field(default_factory=list)
    merged_prs: list[PullSignal] = field(default_factory=list)
    open_pulls: list[PullSignal] = field(default_factory=list)
    remote: bool = False
    verified_deployments: dict[int, str] = field(default_factory=dict)
    provider_deployments: dict[int, str] = field(default_factory=dict)


@dataclass
class DigestResult:
    line: str
    severity: str
    fingerprint: str
    evidence: list[RepoEvidence]
    failures: tuple[str, ...] = ()
    customer_evidence: list[CustomerEvidence] = field(default_factory=list)


@dataclass(frozen=True)
class SlackEntry:
    """One Slack digest bullet. ``action`` is already escaped mrkdwn."""

    owner: str
    action: str
    key: str
    urgency: int = U_REVIEW
    waited: timedelta | None = None
    seq: int = 0


@dataclass
class _MorningNoteEntry:
    payload: dict[str, Any]
    stored_at: float


class MorningNoteCache:
    """In-process morning-note cache: fresh within TTL, otherwise last stored digest."""

    def __init__(self, ttl_seconds: float = MORNING_NOTE_TTL_SECONDS) -> None:
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._entry: _MorningNoteEntry | None = None
        self._refreshing = False

    def reset(self) -> None:
        with self._lock:
            self._entry = None
            self._refreshing = False

    def lookup(self, *, now: float | None = None) -> tuple[dict[str, Any] | None, str]:
        clock = time.monotonic() if now is None else now
        with self._lock:
            if self._entry is None:
                return None, "miss"
            payload = deepcopy(self._entry.payload)
            if clock - self._entry.stored_at < self.ttl_seconds:
                return payload, "fresh"
            return payload, "stale"

    def store(self, payload: dict[str, Any], *, now: float | None = None) -> dict[str, Any]:
        clock = time.monotonic() if now is None else now
        snapshot = deepcopy(payload)
        with self._lock:
            self._entry = _MorningNoteEntry(payload=snapshot, stored_at=clock)
        return deepcopy(snapshot)

    def claim_refresh(self) -> bool:
        with self._lock:
            if self._refreshing:
                return False
            self._refreshing = True
            return True

    def end_refresh(self) -> None:
        with self._lock:
            self._refreshing = False


def loops_registry_path() -> Path:
    override = os.getenv("AIIA_LOOPS_REGISTRY", "")
    return Path(override) if override else Path.home() / ".aiia" / "loops-registry.json"


def load_loops(path: Path | None = None) -> dict:
    target = path or loops_registry_path()
    try:
        data = json.loads(target.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def products_config_path() -> Path:
    override = os.getenv(PRODUCTS_ENV, "")
    if override:
        return Path(override)
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "config" / "digest_products.json"
        if candidate.is_file():
            return candidate
    return here.parents[2] / "config" / "digest_products.json"


def _product_from_row(row: dict[str, Any]) -> DigestProduct | None:
    product_id = str(row.get("id") or "").strip().lower()
    name = str(row.get("name") or "").strip()
    if not product_id or not name:
        return None
    drift = tuple(str(item).strip() for item in (row.get("drift") or ()) if str(item).strip())
    aliases = tuple(
        str(item).strip().lower() for item in (row.get("aliases") or ()) if str(item).strip()
    )
    asks = True
    if "asks" in row:
        asks = bool(row.get("asks"))
    elif str(row.get("owner") or "").strip().lower() == "codex":
        asks = False
    return DigestProduct(
        id=product_id,
        name=name,
        github=str(row.get("github") or "").strip(),
        mount=str(row.get("mount") or product_id).strip(),
        drift=drift,
        aliases=aliases,
        holds=_ints(row.get("holds")),
        asks=asks,
    )


def load_products(path: Path | None = None) -> list[DigestProduct]:
    target = path or products_config_path()
    rows: list[Any] = []
    try:
        data = json.loads(target.read_text())
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict) and isinstance(data.get("products"), list):
        rows = data["products"]
    elif isinstance(data, list):
        rows = data
    if not rows:
        rows = list(FALLBACK_PRODUCTS)
    products = []
    seen: set[str] = set()
    for raw in rows:
        if not isinstance(raw, dict):
            continue
        product = _product_from_row(raw)
        if not product or product.id in seen:
            continue
        seen.add(product.id)
        products.append(product)
    return products or [
        _product_from_row(row) for row in FALLBACK_PRODUCTS if _product_from_row(row)
    ]


def _phase_from_row(raw: Any) -> DigestPhase | None:
    if not isinstance(raw, dict):
        return None
    start = str(raw.get("start") or "").strip()
    if not start:
        return None
    return DigestPhase(
        name=str(raw.get("name") or "Phase 1").strip() or "Phase 1",
        start=start,
        end=str(raw.get("end") or "").strip(),
    )


def _strings(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    return tuple(str(item).strip() for item in raw if str(item).strip())


def _ints(raw: Any) -> tuple[int, ...]:
    if not isinstance(raw, list):
        return ()
    numbers: list[int] = []
    for item in raw:
        try:
            numbers.append(int(item))
        except (TypeError, ValueError):
            continue
    return tuple(numbers)


def _customer_from_row(row: dict[str, Any]) -> DigestCustomer | None:
    customer_id = str(row.get("id") or "").strip().lower()
    name = str(row.get("name") or "").strip()
    if not customer_id or not name:
        return None
    kind = str(row.get("kind") or "").strip().lower()
    consulting = bool(row.get("consulting")) or kind == "consulting"
    return DigestCustomer(
        id=customer_id,
        name=name,
        code=str(row.get("code") or "").strip(),
        products=_strings(row.get("products")),
        agents=_strings(row.get("agents")),
        suites=_strings(row.get("suites")),
        namespaces=_strings(row.get("namespaces")),
        drift=_strings(row.get("drift")),
        branch=str(row.get("branch") or "").strip(),
        tenant=str(row.get("tenant") or "").strip(),
        vercel_project=str(row.get("vercel_project") or row.get("vercel") or "").strip(),
        deploy=str(row.get("deploy") or "").strip(),
        excluded_from_releases=bool(row.get("excluded_from_releases")),
        phase=_phase_from_row(row.get("phase")),
        label_override=str(row.get("label") or "").strip(),
        consulting=consulting,
        no_repo=bool(row.get("no_repo")),
        status_note=str(row.get("status_note") or "").strip(),
    )


def _config_payload(path: Path | None = None) -> dict[str, Any] | None:
    target = path or products_config_path()
    try:
        data = json.loads(target.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load_owners(path: Path | None = None) -> frozenset[str]:
    """Author logins that may receive merge asks. Kept in config, not this module."""
    data = _config_payload(path)
    raw = data.get("owners") if isinstance(data, dict) else None
    if not isinstance(raw, list):
        return frozenset()
    return frozenset(str(item).strip().lower() for item in raw if str(item).strip())


def load_customers(path: Path | None = None) -> list[DigestCustomer]:
    data = _config_payload(path)
    rows: list[Any]
    if data is None or "customers" not in data:
        rows = list(FALLBACK_CUSTOMERS)
    elif isinstance(data.get("customers"), list):
        rows = data["customers"]
    else:
        rows = []
    customers: list[DigestCustomer] = []
    seen: set[str] = set()
    for raw in rows:
        if not isinstance(raw, dict):
            continue
        customer = _customer_from_row(raw)
        if not customer or customer.id in seen:
            continue
        seen.add(customer.id)
        customers.append(customer)
    return customers


def match_product(value: Any, products: Iterable[DigestProduct]) -> DigestProduct | None:
    needle = str(value or "").strip().lower()
    if not needle:
        return None
    compact = needle.replace("_", "-")
    for product in products:
        tokens = product.tokens()
        if needle in tokens or compact in tokens:
            return product
    return None


def map_agent_to_product(
    agent: dict[str, Any], products: Iterable[DigestProduct] | None = None
) -> DigestProduct | None:
    """Map a Studio agent to a digest product. Tolerates missing handles/kind."""
    catalog = list(products) if products is not None else load_products()
    handles = agent.get("handles")
    if isinstance(handles, list):
        for handle in handles:
            matched = match_product(handle, catalog)
            if matched:
                return matched
    elif isinstance(handles, str):
        matched = match_product(handles, catalog)
        if matched:
            return matched
    kind = agent.get("kind")
    if kind:
        matched = match_product(kind, catalog)
        if matched:
            return matched
    for key in ("suite", "memory_namespace", "repo_id", "repo"):
        matched = match_product(agent.get(key), catalog)
        if matched:
            return matched
    try:
        from local_brain.command_center.agent_suites import infer_suite
    except ImportError:
        return None
    return match_product(infer_suite(agent), catalog)


def _normalize_name(value: Any) -> str:
    return " ".join(str(value or "").lower().split())


def map_agent_to_customers(
    agent: dict[str, Any], customers: Iterable[DigestCustomer]
) -> list[DigestCustomer]:
    """Map a Studio agent to customers. Name, handles, namespace; no guessing."""
    catalog = list(customers)
    hits: list[DigestCustomer] = []
    name = _normalize_name(agent.get("name"))
    handles = agent.get("handles")
    handle_tokens = (
        {_normalize_name(item) for item in handles if str(item).strip()}
        if isinstance(handles, list)
        else set()
    )
    namespace = _normalize_name(agent.get("memory_namespace"))
    for customer in catalog:
        named = {_normalize_name(item) for item in customer.agents}
        if name and (
            name in named
            or any(token and (token == name or token in name or name in token) for token in named)
            or customer.name.lower() in name
        ):
            hits.append(customer)
            continue
        if handle_tokens & customer.tokens():
            hits.append(customer)
            continue
        if namespace and namespace in {_normalize_name(item) for item in customer.namespaces}:
            hits.append(customer)
    return hits


def digest_key(date: str) -> str:
    return f"digest:{date}"


def escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _first_line(text, limit: int = VERDICT_CHARS) -> str:
    for line in str(text or "").splitlines():
        line = line.strip().lstrip("#*- ").strip()
        if line:
            return line[:limit]
    return ""


def _short_title(text: Any, limit: int = TITLE_CHARS) -> str:
    title = " ".join(str(text or "").split())
    if len(title) <= limit:
        return title
    return title[: limit - 1].rstrip() + "…"


def _agent_waiting(item: dict[str, Any]) -> bool:
    return (
        item.get("status") == "completed"
        and item.get("review_status", "unreviewed") == "unreviewed"
        and not item.get("dismissed_at")
        and str(item.get("result") or "").strip()
    )


def _agent_failed_today(item: dict[str, Any], date: str) -> bool:
    stamp = str(item.get("completed_at") or item.get("updated_at") or "")
    return item.get("status") == "failed" and stamp[:10] == date


def _agent_loop_paused(agent: dict[str, Any]) -> bool:
    if agent.get("retired"):
        return False
    if str(agent.get("loop_skip_reason") or "") == "awaiting_review":
        return False
    if agent.get("loop_enabled"):
        return False
    return bool(str(agent.get("loop_task") or "").strip())


def _agent_line(agent: dict, assignments: list[dict], runs: int, date: str) -> str:
    agent_id = agent.get("id")
    waiting = failed = 0
    for item in assignments:
        if item.get("agent_id") != agent_id:
            continue
        if _agent_failed_today(item, date):
            failed += 1
        elif _agent_waiting(item):
            waiting += 1
    parts = [f"{runs} run{'s' if runs != 1 else ''}"]
    if waiting:
        parts.append(f"{waiting} waiting review")
    if failed:
        parts.append(f"{failed} failed")
    if not agent.get("loop_enabled"):
        parts.append("no schedule")
    line = f"- {agent.get('name') or agent_id}: " + ", ".join(parts)
    if str(agent.get("last_run_at") or "")[:10] == date:
        verdict = _first_line(agent.get("last_error") or agent.get("last_result"))
        if verdict:
            line += f" — {verdict}"
    return line


def watched_repo_ids(
    mounts: dict[str, Path] | None = None,
    products: Iterable[DigestProduct] | None = None,
) -> list[str]:
    catalog = list(products) if products is not None else load_products()
    ids: list[str] = []
    seen: set[str] = set()
    for product in catalog:
        if product.mount and product.mount not in seen:
            ids.append(product.mount)
            seen.add(product.mount)
    if ids:
        return ids
    mounts = mounts if mounts is not None else repos.REPO_MOUNTS
    known = [repo_id for repo_id in PREFERRED_REPOS if repo_id in mounts]
    extras = [repo_id for repo_id in mounts if repo_id not in known]
    return known + extras


def _git_read(path: Path, *args: str) -> str | None:
    return repos._git_checked(path, *args)


def github_slug_from_remote(remote: str) -> str:
    """Owner/repo from a GitHub remote, including HTTPS URLs with userinfo.

    ``repository_tools._origin_slug`` only accepts bare github.com hosts. Cloud
    checkouts and some Mini remotes rewrite origin to
    ``https://x-access-token:…@github.com/owner/repo.git``. Never return the
    remote itself — only the slug — so tokens cannot leak into the digest line.
    """
    slug = str(remote or "").strip()
    if slug in {"", "unavailable"}:
        return ""
    if slug.startswith("git@github.com:"):
        slug = slug.split(":", 1)[1]
    else:
        parsed = urlsplit(slug)
        host = (parsed.hostname or "").lower()
        if host != "github.com" or not parsed.path:
            return ""
        slug = parsed.path.lstrip("/")
    slug = slug.removesuffix(".git").strip("/")
    return slug if repos._GITHUB_SLUG.fullmatch(slug) else ""


def _github_slug(path: Path) -> str:
    return repos._origin_slug(path) or github_slug_from_remote(
        repos._git(path, "remote", "get-url", "origin")
    )


def _ref_exists(git_read: GitRead, path: Path, ref: str) -> bool:
    value = git_read(path, "rev-parse", "--verify", "--quiet", ref)
    return bool(value)


def _first_ref(git_read: GitRead, path: Path, candidates: tuple[str, ...]) -> str | None:
    for ref in candidates:
        if _ref_exists(git_read, path, ref):
            return ref
    return None


def _behind_count(git_read: GitRead, path: Path, older: str, newer: str) -> int | None:
    raw = git_read(path, "rev-list", "--count", f"{older}..{newer}")
    if raw is None or not raw.isdigit():
        return None
    return int(raw)


def _alumni_ref(git_read: GitRead, path: Path) -> str | None:
    exact = _first_ref(git_read, path, ALUMNI_EXACT_CANDIDATES)
    if exact:
        return exact
    listed = git_read(
        path, "for-each-ref", "--format=%(refname:short)", "refs/heads", "refs/remotes"
    )
    if listed is None:
        return None
    matches = [
        line.strip()
        for line in listed.splitlines()
        if any(line.strip().startswith(prefix) for prefix in ALUMNI_PREFIXES)
    ]
    return sorted(matches)[0] if matches else None


def _github_branch(ref: str) -> str:
    for prefix in ("refs/heads/", "refs/remotes/origin/", "origin/"):
        if ref.startswith(prefix):
            return ref.removeprefix(prefix)
    # Tags and another remote's branches do not name branches in origin.
    return "" if ref.startswith("refs/") else ref


def _configured_drift(
    git_read: GitRead,
    path: Path,
    main_ref: str | None,
    repo_id: str,
    labels: tuple[str, ...],
    github: str = "",
) -> list[DriftSignal]:
    if not main_ref or not labels:
        return []
    signals: list[DriftSignal] = []
    for label in labels:
        if label == "production":
            ref = _first_ref(git_read, path, PRODUCTION_REF_CANDIDATES)
        elif label == "alumni":
            ref = _alumni_ref(git_read, path)
        else:
            ref = _first_ref(git_read, path, (f"origin/{label}", label))
        if not ref:
            continue
        behind = _behind_count(git_read, path, ref, main_ref)
        if behind is None:
            continue
        if behind > 0:
            signals.append(DriftSignal(repo_id, label, behind, ref, main_ref, github))
    return signals


def _mindmoor_drift(git_read: GitRead, path: Path, main_ref: str | None) -> list[DriftSignal]:
    return _configured_drift(git_read, path, main_ref, "mindmoor", ("production", "alumni"))


def _github_failure_code(exc: BaseException) -> str:
    if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
        return DATA_UNAVAILABLE
    text = str(exc)
    return text if text.startswith("github_") else "github_api_unavailable"


_GITHUB_SOURCE_ERRORS = (OSError, RuntimeError, TimeoutError, subprocess.TimeoutExpired)


def _open_pr_rows(github_api: GitHubApi, slug: str, failures: list[str]) -> list[dict[str, Any]]:
    try:
        pulls = github_api(f"repos/{slug}/pulls?state=open&per_page={PR_LIST_LIMIT}")
    except _GITHUB_SOURCE_ERRORS as exc:
        failures.append(_github_failure_code(exc))
        return []
    if not isinstance(pulls, list):
        failures.append("github_api_unexpected_shape")
        return []
    return [row for row in pulls if isinstance(row, dict)]


def _failing_ci_count(github_api: GitHubApi, slug: str, failures: list[str]) -> int | None:
    try:
        payload = github_api(
            f"repos/{slug}/actions/runs?branch=main&per_page={CI_RUN_LIMIT}&page=1"
        )
    except _GITHUB_SOURCE_ERRORS as exc:
        failures.append(_github_failure_code(exc))
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("workflow_runs"), list):
        failures.append("github_api_unexpected_shape")
        return None
    seen: set[str] = set()
    failing = 0
    for raw in payload["workflow_runs"]:
        if not isinstance(raw, dict):
            continue
        head = str(raw.get("head_branch") or "main")
        if head not in {"main", "master"}:
            continue
        name = str(raw.get("name") or head or "workflow")
        if name in seen:
            continue
        seen.add(name)
        if raw.get("status") == "completed" and raw.get("conclusion") == "failure":
            failing += 1
    return failing


def _conflict_count(
    github_api: GitHubApi, slug: str, pulls: list[dict[str, Any]], failures: list[str]
) -> int | None:
    if not pulls:
        return 0
    conflicts = 0
    checked = 0
    candidates = [row for row in pulls if not _row_is_inactive(row)]
    for row in candidates[:PR_DETAIL_CAP]:
        number = row.get("number")
        mergeable = row.get("mergeable")
        state = str(row.get("mergeable_state") or "")
        if mergeable is None and not state and isinstance(number, int):
            try:
                detail = github_api(f"repos/{slug}/pulls/{number}")
            except _GITHUB_SOURCE_ERRORS as exc:
                failures.append(_github_failure_code(exc))
                return None
            if not isinstance(detail, dict):
                failures.append("github_api_unexpected_shape")
                return None
            mergeable = detail.get("mergeable")
            state = str(detail.get("mergeable_state") or "")
            row["mergeable"] = mergeable
            row["mergeable_state"] = state
            if "draft" in detail:
                row["draft"] = detail.get("draft")
            if detail.get("title"):
                row["title"] = detail.get("title")
        if _row_is_inactive(row):
            continue
        checked += 1
        if mergeable is False or state in {"dirty"}:
            conflicts += 1
    if checked == 0:
        return 0
    return conflicts


def _merged_pr_rows(github_api: GitHubApi, slug: str, since: datetime) -> list[PullSignal]:
    try:
        pulls = github_api(
            f"repos/{slug}/pulls?state=closed&base=main&sort=updated"
            f"&direction=desc&per_page={PR_LIST_LIMIT}"
        )
    except _GITHUB_SOURCE_ERRORS:
        return []
    if not isinstance(pulls, list):
        return []
    merged: list[PullSignal] = []
    for row in pulls:
        if not isinstance(row, dict) or not row.get("merged_at"):
            continue
        try:
            when = datetime.fromisoformat(str(row["merged_at"]).replace("Z", "+00:00"))
        except ValueError:
            continue
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        if when < since:
            continue
        pull = _pull_from_row(row)
        if pull:
            pull.merged = True
            pull.sha = str(row.get("merge_commit_sha") or "")
            merged.append(pull)
    return merged


def _production_target(api: GitHubApi, slug: str, sha: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        return ""
    try:
        rows = api(f"repos/{slug}/deployments?sha={sha}&per_page=10")
        if not isinstance(rows, list):
            return ""
        for row in rows:
            if not isinstance(row, dict) or row.get("sha") != sha:
                continue
            target = row.get("environment")
            if target not in ("Production", "production", f"Production – {slug.split('/')[-1]}"):
                continue
            deployment_id = row.get("id")
            if type(deployment_id) is not int:
                continue
            statuses = api(f"repos/{slug}/deployments/{deployment_id}/statuses?per_page=1")
            if (
                isinstance(statuses, list)
                and statuses
                and isinstance(statuses[0], dict)
                and statuses[0].get("state") == "success"
            ):
                return target
            break
    except _GITHUB_SOURCE_ERRORS:
        pass
    return ""


def _label_names(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    names: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            name = str(item.get("name") or "").strip().lower()
        else:
            name = str(item or "").strip().lower()
        if name:
            names.append(name)
    return tuple(names)


def _pull_from_row(row: dict[str, Any]) -> PullSignal | None:
    number = row.get("number")
    if not isinstance(number, int):
        return None
    head = row.get("head") if isinstance(row.get("head"), dict) else {}
    user = row.get("user") if isinstance(row.get("user"), dict) else {}
    mergeable = row.get("mergeable")
    author = str(user.get("login") or row.get("author") or "").strip()
    return PullSignal(
        number=number,
        title=str(row.get("title") or "")[:200],
        draft=bool(row.get("draft")),
        mergeable=mergeable if isinstance(mergeable, bool) else None,
        mergeable_state=str(row.get("mergeable_state") or ""),
        sha=str(head.get("sha") or ""),
        merged=bool(row.get("merged_at") or row.get("merged")),
        author=author,
        head_ref=str(head.get("ref") or row.get("head_ref") or "").strip(),
        labels=_label_names(row.get("labels")),
        updated_at=str(row.get("updated_at") or ""),
        created_at=str(row.get("created_at") or ""),
        review_requested=bool(row.get("requested_reviewers") or row.get("requested_teams")),
    )


def _row_is_inactive(row: dict[str, Any]) -> bool:
    """Draft or superseded list rows are background, not conflict tallies."""
    if row.get("draft"):
        return True
    return _title_or_labels_superseded(str(row.get("title") or ""), _label_names(row.get("labels")))


def _title_or_labels_superseded(title: str, labels: Iterable[str]) -> bool:
    if SUPERSEDED_LABELS.intersection({str(item).strip().lower() for item in labels}):
        return True
    lowered = title.lower()
    return lowered.startswith("superseded") or "superseded by" in lowered


def _pull_is_dependabot(pull: PullSignal) -> bool:
    login = pull.author.lower()
    ref = pull.head_ref.lower()
    return (
        login in DEPENDABOT_AUTHORS
        or "dependabot" in login
        or ref.startswith(DEPENDABOT_HEAD_PREFIX)
    )


def _pull_is_codex(pull: PullSignal) -> bool:
    return pull.head_ref.lower().startswith(CODEX_HEAD_PREFIX)


def _pull_held(pull: PullSignal, holds: Iterable[int] = ()) -> bool:
    if pull.number in set(holds):
        return True
    return bool(HOLD_LABELS.intersection(pull.labels))


def _pull_superseded(pull: PullSignal) -> bool:
    return _title_or_labels_superseded(pull.title, pull.labels)


def _pull_is_skipped(pull: PullSignal) -> bool:
    """Same set `_skipped_part` reports: Dependabot and Codex drafts."""
    return _pull_is_dependabot(pull) or (pull.draft and _pull_is_codex(pull))


def _pull_counts_as_blocker(pull: PullSignal, holds: Iterable[int] = ()) -> bool:
    """Only non-draft open PRs can turn a product line red."""
    if pull.draft or pull.merged or _pull_superseded(pull) or _pull_held(pull, holds):
        return False
    return not _pull_is_skipped(pull)


def _eric_owned_ready(pull: PullSignal) -> bool:
    if pull.draft or _pull_is_codex(pull) or _pull_is_dependabot(pull):
        return False
    if pull.author.lower() not in load_owners():
        return False
    return _pull_ready(pull)


def _evidence_has_pulls(evidence: RepoEvidence | None) -> bool:
    return bool(evidence and (evidence.mounted or evidence.remote))


def _pr_number_list(pulls: Iterable[PullSignal]) -> str:
    return ", ".join(f"#{pull.number}" for pull in pulls)


def _skipped_part(pulls: Iterable[PullSignal]) -> str:
    rows = list(pulls)
    dependabot = [pull for pull in rows if _pull_is_dependabot(pull)]
    codex_drafts = [pull for pull in rows if pull.draft and _pull_is_codex(pull)]
    bits: list[str] = []
    if dependabot:
        bits.append(f"{len(dependabot)} dependabot ({_pr_number_list(dependabot)})")
    if codex_drafts:
        bits.append(f"{len(codex_drafts)} codex drafts ({_pr_number_list(codex_drafts)})")
    return "skipped: " + ", ".join(bits) if bits else ""


def _enrich_pull_checks(github_api: GitHubApi, slug: str, pulls: list[PullSignal]) -> None:
    for pull in pulls[:PR_DETAIL_CAP]:
        if pull.checks or pull.mergeable_state in {
            "clean",
            "dirty",
            "blocked",
            "draft",
        }:
            continue
        if not pull.sha:
            continue
        try:
            status = github_api(f"repos/{slug}/commits/{pull.sha}/status")
        except _GITHUB_SOURCE_ERRORS:
            continue
        if isinstance(status, dict):
            pull.checks = str(status.get("state") or "")


def _pull_conflicted(pull: PullSignal) -> bool:
    return pull.mergeable is False or pull.mergeable_state in {"dirty"}


def _pull_checks_failing(pull: PullSignal) -> bool:
    if pull.checks in {"failure", "error"}:
        return True
    return pull.mergeable_state in {"unstable"} or (
        pull.mergeable_state == "blocked" and not pull.draft
    )


def _pull_ready(pull: PullSignal) -> bool:
    if _pull_conflicted(pull) or _pull_checks_failing(pull):
        return False
    if pull.checks in {"pending"}:
        return False
    if pull.mergeable_state in {"clean", "has_hooks"}:
        return True
    if pull.mergeable is True and pull.mergeable_state not in {"dirty", "unstable", "blocked"}:
        return True
    return pull.checks == "success" and pull.mergeable is not False


def collect_repo_evidence(
    repo_id: str,
    *,
    git_read: GitRead | None = None,
    github_api: GitHubApi | None = None,
    mounts: dict[str, Path] | None = None,
    drift_refs: tuple[str, ...] | None = None,
    now: datetime | None = None,
    github_slug: str = "",
) -> RepoEvidence:
    git_read = git_read or _git_read
    github_api = github_api or repos._github_api
    mounts = mounts if mounts is not None else repos.REPO_MOUNTS
    path = mounts.get(repo_id)
    mounted = bool(path and (path / ".git").exists())
    configured = str(github_slug or "").strip()
    slug = _github_slug(path) if mounted else ""
    if not slug and configured and repos._GITHUB_SLUG.fullmatch(configured):
        slug = configured
    if not mounted and not slug:
        return RepoEvidence(repo_id=repo_id, mounted=False, complete=True, remote=False)

    failures: list[str] = []
    behind_main = None
    recent_commits = None
    main_ref = None
    if mounted:
        main_ref = _first_ref(git_read, path, MAIN_REF_CANDIDATES)
        head = git_read(path, "rev-parse", "--verify", "HEAD")
        if head is None:
            failures.append("git_head_failed")
        if main_ref and head:
            behind_main = _behind_count(git_read, path, "HEAD", main_ref)
            if behind_main is None:
                failures.append("git_behind_main_failed")
        recent_raw = git_read(path, "rev-list", "--count", "--since=24.hours", "HEAD")
        recent_commits = (
            int(recent_raw) if recent_raw is not None and recent_raw.isdigit() else None
        )
        if recent_raw is None:
            failures.append("git_recent_commits_failed")

    open_prs = failing_ci = merge_conflicts = None
    merged_prs: list[PullSignal] = []
    open_pulls: list[PullSignal] = []
    if slug:
        pulls = _open_pr_rows(github_api, slug, failures)
        if (
            "github_api_unavailable" not in failures
            and "github_api_unexpected_shape" not in failures
        ):
            open_prs = len(pulls)
            merge_conflicts = _conflict_count(github_api, slug, pulls, failures)
            open_pulls = [pull for row in pulls if (pull := _pull_from_row(row))]
            _enrich_pull_checks(github_api, slug, open_pulls)
        failing_ci = _failing_ci_count(github_api, slug, failures)
        clock = now or datetime.now(timezone.utc)
        if clock.tzinfo is None:
            clock = clock.replace(tzinfo=timezone.utc)
        merged_prs = _merged_pr_rows(github_api, slug, clock - SHIPPED_WINDOW)
    elif mounted:
        failures.append("github_origin_missing")

    drift: list[DriftSignal] = []
    if mounted:
        if drift_refs is None and repo_id == "mindmoor":
            drift_refs = ("production", "alumni")
        drift = _configured_drift(git_read, path, main_ref, repo_id, drift_refs or (), slug)

    moved: list[str] = []
    stuck: list[str] = []
    label = repos.REPO_NAMES.get(repo_id, repo_id)
    if open_prs:
        moved.append(f"{label} {open_prs} PR{'s' if open_prs != 1 else ''}")
    elif recent_commits:
        moved.append(f"{label} {recent_commits} commit{'s' if recent_commits != 1 else ''}")
    if failing_ci:
        stuck.append(f"{label} CI")
    if merge_conflicts:
        stuck.append(f"{label} conflict")
    if behind_main and behind_main > 0 and (repo_id != "mindmoor" or not drift):
        stuck.append(f"{label} −{behind_main} behind main")

    verified_deployments: dict[int, str] = {}
    receipt = verified_receipt(slug, now)
    if mounted and receipt:
        for pull in merged_prs:
            if re.fullmatch(r"[0-9a-f]{40}", pull.sha):
                ancestor = git_read(path, "merge-base", pull.sha, receipt["sha"])
                if ancestor == pull.sha:
                    verified_deployments[pull.number] = receipt["environment"]

    unique_failures = tuple(dict.fromkeys(failures))
    return RepoEvidence(
        repo_id=repo_id,
        mounted=mounted,
        complete=not unique_failures,
        open_prs=open_prs,
        failing_ci=failing_ci,
        merge_conflicts=merge_conflicts,
        behind_main=behind_main,
        recent_commits=recent_commits,
        drift=drift,
        failures=unique_failures,
        moved=moved,
        stuck=stuck,
        merged_prs=merged_prs,
        open_pulls=open_pulls,
        remote=bool(slug),
        verified_deployments=verified_deployments,
        provider_deployments={
            p.number: target
            for p in merged_prs[:2]
            if p.number not in verified_deployments
            and (target := _production_target(github_api, slug, p.sha))
        },
    )


def format_digest_line(evidence: list[RepoEvidence], *, limit: int = DIGEST_LINE_MAX) -> str:
    mounted = [row for row in evidence if row.mounted]
    if not mounted:
        return "INCOMPLETE: no mounted repos"

    moved = [item for row in mounted for item in row.moved]
    stuck = [item for row in mounted for item in row.stuck]
    drift = [
        f"{signal.repo_id} {signal.ref} −{signal.behind_main} behind main"
        for row in mounted
        for signal in row.drift
    ]
    incomplete = [row.repo_id for row in mounted if not row.complete]
    material = bool(stuck or drift)

    if not material and not incomplete:
        return "CLEAR: no material drift/CI"

    parts: list[str] = []
    if moved:
        parts.append("Moved: " + ", ".join(moved))
    if stuck:
        parts.append("Stuck: " + ", ".join(stuck))
    elif material or incomplete:
        parts.append("Stuck: —")
    if drift:
        parts.append("Drift: " + ", ".join(drift))
    if incomplete:
        parts.append("Incomplete: " + ", ".join(incomplete))
    line = " | ".join(parts) or "CLEAR: no material drift/CI"
    if len(line) <= limit:
        return line
    return line[: limit - 1].rstrip() + "…"


def classify_digest(evidence: list[RepoEvidence]) -> str:
    mounted = [row for row in evidence if row.mounted]
    if not mounted:
        return "incomplete"
    if any(not row.complete for row in mounted):
        return "incomplete"
    if any(row.stuck or row.drift for row in mounted):
        return "stuck"
    if any((row.behind_main or 0) > 0 for row in mounted):
        return "stuck"
    return "clear"


def _fingerprint(evidence: list[RepoEvidence]) -> str:
    payload = []
    for row in evidence:
        payload.append(
            {
                "id": row.repo_id,
                "mounted": row.mounted,
                "complete": row.complete,
                "open_prs": row.open_prs,
                "failing_ci": row.failing_ci,
                "merge_conflicts": row.merge_conflicts,
                "behind_main": row.behind_main,
                "recent_commits": row.recent_commits,
                "drift": [(s.ref, s.behind_main) for s in row.drift],
                "failures": row.failures,
                "merged": [pull.number for pull in row.merged_prs],
            }
        )
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _customer_ref_candidates(customer: DigestCustomer) -> tuple[str, ...]:
    names: list[str] = []
    if customer.branch:
        names.append(customer.branch)
    if customer.tenant and customer.tenant not in names:
        names.extend((customer.tenant, f"tenant/{customer.tenant}", f"release/{customer.tenant}"))
    candidates: list[str] = []
    for name in names:
        candidates.append(f"origin/{name}")
        candidates.append(name)
    return tuple(dict.fromkeys(candidates))


def collect_customer_evidence(
    customers: Iterable[DigestCustomer],
    *,
    products: Iterable[DigestProduct],
    git_read: GitRead | None = None,
    mounts: dict[str, Path] | None = None,
) -> list[CustomerEvidence]:
    """Main-not-on-customer-branch counts. Missing refs stay unset — never invented."""
    git_read = git_read or _git_read
    mounts = mounts if mounts is not None else repos.REPO_MOUNTS
    catalog = {product.id: product for product in products}
    rows: list[CustomerEvidence] = []
    for customer in customers:
        if not customer.mapped() or not (customer.branch or customer.tenant):
            rows.append(CustomerEvidence(customer_id=customer.id))
            continue
        comparison = None
        ref_found = False
        for product_id in customer.products:
            product = catalog.get(product_id)
            if not product or not product.mount:
                continue
            path = mounts.get(product.mount)
            if not path or not (path / ".git").exists():
                continue
            main_ref = _first_ref(git_read, path, MAIN_REF_CANDIDATES)
            customer_ref = _first_ref(git_read, path, _customer_ref_candidates(customer))
            if not main_ref or not customer_ref:
                continue
            ref_found = True
            count = _behind_count(git_read, path, customer_ref, main_ref)
            if count is not None and (comparison is None or count > comparison.behind_main):
                comparison = DriftSignal(
                    product.mount,
                    customer.branch or customer.tenant,
                    count,
                    customer_ref,
                    main_ref,
                    _github_slug(path) or product.github,
                )
        rows.append(
            CustomerEvidence(
                customer_id=customer.id,
                behind_main=comparison.behind_main if comparison else None,
                ref_found=ref_found,
                comparison=comparison,
            )
        )
    return rows


def _unavailable_repo_evidence(repo_id: str, mounts: dict[str, Path]) -> RepoEvidence:
    path = mounts.get(repo_id)
    mounted = bool(path and (path / ".git").exists())
    return RepoEvidence(
        repo_id=repo_id,
        mounted=mounted,
        complete=False,
        failures=(DATA_UNAVAILABLE,),
    )


def _collect_digest_sources(
    *,
    repo_ids: list[str],
    repo_job: Callable[[str], RepoEvidence],
    customer_job: Callable[[], list[CustomerEvidence]],
    mounts: dict[str, Path],
    timeout: float,
) -> tuple[list[RepoEvidence], list[CustomerEvidence]]:
    """Run per-repo and customer collectors in parallel; slow sources time out."""
    workers = min(8, max(1, len(repo_ids) + 1))
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="digest-source")
    try:
        repo_futures = {pool.submit(repo_job, repo_id): repo_id for repo_id in repo_ids}
        customer_future = pool.submit(customer_job)
        _, not_done = wait([*repo_futures, customer_future], timeout=timeout)
        evidence_by_id: dict[str, RepoEvidence] = {}
        for future, repo_id in repo_futures.items():
            if future in not_done:
                evidence_by_id[repo_id] = _unavailable_repo_evidence(repo_id, mounts)
                continue
            try:
                evidence_by_id[repo_id] = future.result()
            except (TimeoutError, subprocess.TimeoutExpired):
                evidence_by_id[repo_id] = _unavailable_repo_evidence(repo_id, mounts)
        if customer_future in not_done:
            customer_rows: list[CustomerEvidence] = []
        else:
            try:
                customer_rows = customer_future.result()
            except (TimeoutError, subprocess.TimeoutExpired):
                customer_rows = []
        return [evidence_by_id[repo_id] for repo_id in repo_ids], customer_rows
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def collect_digest(
    *,
    git_read: GitRead | None = None,
    github_api: GitHubApi | None = None,
    mounts: dict[str, Path] | None = None,
    products: Iterable[DigestProduct] | None = None,
    customers: Iterable[DigestCustomer] | None = None,
    now: datetime | None = None,
    source_timeout: float | None = None,
) -> DigestResult:
    mounts = mounts if mounts is not None else repos.REPO_MOUNTS
    catalog = list(products) if products is not None else load_products()
    roster = list(customers) if customers is not None else load_customers()
    drift_by_mount = {product.mount: product.drift for product in catalog if product.mount}
    slug_by_mount = {product.mount: product.github for product in catalog if product.mount}
    timeout = SOURCE_TIMEOUT_SECONDS if source_timeout is None else source_timeout

    def repo_job(repo_id: str) -> RepoEvidence:
        return collect_repo_evidence(
            repo_id,
            git_read=git_read,
            github_api=github_api,
            mounts=mounts,
            drift_refs=drift_by_mount.get(repo_id) or None,
            now=now,
            github_slug=slug_by_mount.get(repo_id, ""),
        )

    def customer_job() -> list[CustomerEvidence]:
        return collect_customer_evidence(roster, products=catalog, git_read=git_read, mounts=mounts)

    evidence, customer_rows = _collect_digest_sources(
        repo_ids=watched_repo_ids(mounts, catalog),
        repo_job=repo_job,
        customer_job=customer_job,
        mounts=mounts,
        timeout=timeout,
    )
    line = format_digest_line(evidence)
    return DigestResult(
        line=line,
        severity=classify_digest(evidence),
        fingerprint=_fingerprint(evidence),
        evidence=evidence,
        failures=tuple(item for row in evidence for item in row.failures),
        customer_evidence=customer_rows,
    )


def repo_section_lines(evidence: list[RepoEvidence]) -> list[str]:
    """Legacy Repos bullets. Tokens never enter these lines."""
    summary = format_digest_line(evidence)
    parts = [part.strip() for part in summary.split(" | ") if part.strip()]
    return ["", "Repos", *[f"- {part}" for part in parts]]


def _pr_bits(pulls: Iterable[PullSignal], suffix: str = "") -> list[str]:
    bits: list[str] = []
    for pull in pulls:
        title = _short_title(pull.title, 28)
        bit = f"#{pull.number}" + (f" {title}" if title else "")
        if suffix:
            bit = f"#{pull.number} {suffix}"
        bits.append(bit)
    return bits


def _join_segments(parts: list[str], empty: str = "none") -> str:
    cleaned = [part for part in parts if part]
    return ", ".join(cleaned) if cleaned else empty


def _shipped_segment(evidence: RepoEvidence | None) -> str:
    if not evidence or not evidence.merged_prs:
        return "none"
    pulls = evidence.merged_prs
    if len(pulls) == 1:
        return _join_segments(_pr_bits(pulls))
    bits = _pr_bits(pulls[:2])
    extra = len(pulls) - len(bits)
    if extra:
        bits.append(f"+{extra}")
    return f"{len(pulls)} PRs (" + ", ".join(bits) + ")"


def _blocked_segment(
    evidence: RepoEvidence | None,
    *,
    paused: list[str],
    failed_agents: int,
    failing_tasks: list[str],
    holds: Iterable[int] = (),
) -> str:
    parts: list[str] = []
    if _evidence_has_pulls(evidence) and evidence is not None:
        if evidence.failing_ci:
            parts.append("CI on main")
        held = set(holds)
        for pull in evidence.open_pulls:
            if not _pull_counts_as_blocker(pull, held):
                continue
            if _pull_conflicted(pull):
                parts.append(f"#{pull.number} conflict")
            elif _pull_checks_failing(pull):
                parts.append(f"#{pull.number} checks")
        for signal in evidence.drift:
            parts.append(f"{signal.ref} −{signal.behind_main}")
    if paused:
        if len(paused) == 1:
            parts.append(f"{paused[0]} paused")
        else:
            parts.append(f"{len(paused)} paused loops")
    if failed_agents:
        parts.append(f"{failed_agents} failed")
    parts.extend(f"{name} failed" for name in failing_tasks)
    return _join_segments(parts)


def _waiting_segment(
    evidence: RepoEvidence | None,
    *,
    review: int,
    holds: Iterable[int] = (),
    asks: bool = True,
) -> str:
    parts: list[str] = []
    if asks and _evidence_has_pulls(evidence) and evidence is not None:
        ready_merge = [
            pull
            for pull in evidence.open_pulls
            if not _pull_held(pull, holds) and _eric_owned_ready(pull)
        ]
        parts.extend(_pr_bits(ready_merge, "merge"))
    if review:
        parts.append(f"{review} review")
    return _join_segments(parts)


def phase_note(phase: DigestPhase | None, date: str) -> str:
    if not phase or not phase.start:
        return ""
    try:
        today = datetime.strptime(date[:10], "%Y-%m-%d").date()
        start = datetime.strptime(phase.start, "%Y-%m-%d").date()
    except ValueError:
        return ""
    if today < start:
        days = (start - today).days
        return f"{days} day{'s' if days != 1 else ''} to kickoff"
    end = None
    if phase.end:
        try:
            end = datetime.strptime(phase.end, "%Y-%m-%d").date()
        except ValueError:
            end = None
    if end and today > end:
        return f"{phase.name} ended"
    elapsed = (today - start).days
    if elapsed == 0:
        return "kickoff today"
    return f"{elapsed} day{'s' if elapsed != 1 else ''} into {phase.name}"


def format_customer_line(
    customer: DigestCustomer,
    *,
    product_evidence: list[RepoEvidence] | None = None,
    customer_evidence: CustomerEvidence | None = None,
    review: int = 0,
    paused: list[str] | None = None,
    failed_agents: int = 0,
    date: str = "",
    limit: int = PRODUCT_LINE_MAX,
) -> str:
    if customer.consulting or customer.no_repo:
        note = customer.status_note.strip() or "no repo, consulting"
        return f"{customer.label()}: {note}"
    if not customer.mapped():
        return f"{customer.label()}: not mapped yet"
    paused = paused or []
    blocked_parts: list[str] = []
    if customer_evidence and customer_evidence.behind_main and customer_evidence.behind_main > 0:
        blocked_parts.append(
            f"main −{customer_evidence.behind_main} not on {customer.code or customer.id}"
        )
    wanted = set(customer.drift)
    for row in product_evidence or []:
        for signal in row.drift:
            if wanted and signal.ref in wanted:
                blocked_parts.append(f"{signal.ref} −{signal.behind_main}")
    if paused:
        if len(paused) == 1:
            blocked_parts.append(f"{paused[0]} paused")
        else:
            blocked_parts.append(f"{len(paused)} paused loops")
    if failed_agents:
        blocked_parts.append(f"{failed_agents} failed")
    line = (
        f"{customer.label()}: shipped none | blocked {_join_segments(blocked_parts)} | "
        f"waiting on you {_waiting_segment(None, review=review)}"
    )
    note = phase_note(customer.phase, date)
    if note:
        line += f" · {note}"
    if len(line) <= limit:
        return line
    return line[: limit - 1].rstrip() + "…"


def format_product_line(
    product: DigestProduct,
    evidence: RepoEvidence | None = None,
    *,
    paused: list[str] | None = None,
    review: int = 0,
    failed_agents: int = 0,
    failing_tasks: list[str] | None = None,
    limit: int = PRODUCT_LINE_MAX,
) -> str:
    paused = paused or []
    failing_tasks = failing_tasks or []
    readable = bool(evidence and (evidence.mounted or evidence.remote))
    unreadable = bool(readable and not evidence.complete and evidence.open_prs is None)
    block_kwargs = {
        "paused": paused,
        "failed_agents": failed_agents,
        "failing_tasks": failing_tasks,
        "holds": product.holds,
    }
    wait_kwargs = {"review": review, "holds": product.holds, "asks": product.asks}
    if not readable:
        note = "no repo mounted"
        extras: list[str] = []
        blocked = _blocked_segment(None, **block_kwargs)
        waiting = _waiting_segment(None, **wait_kwargs)
        if blocked != "none":
            extras.append(f"blocked {blocked}")
        if waiting != "none":
            extras.append(f"waiting on you {waiting}")
        line = f"{product.name}: " + " | ".join([note, *extras])
    elif unreadable:
        blocked = _blocked_segment(evidence, **block_kwargs)
        waiting = _waiting_segment(evidence, **wait_kwargs)
        extras = ["repo unreadable"]
        if blocked != "none":
            extras.append(f"blocked {blocked}")
        if waiting != "none":
            extras.append(f"waiting on you {waiting}")
        line = f"{product.name}: " + " | ".join(extras)
    else:
        shipped = _shipped_segment(evidence)
        blocked = _blocked_segment(evidence, **block_kwargs)
        waiting = _waiting_segment(evidence, **wait_kwargs)
        line = f"{product.name}: shipped {shipped} | blocked {blocked} | waiting on you {waiting}"
    if len(line) <= limit:
        return line
    return line[: limit - 1].rstrip() + "…"


def _decision_preferred(item: dict[str, Any], products: list[DigestProduct]) -> bool:
    if str(item.get("source") or "") == "slack":
        return True
    return match_product(item.get("project"), products) is not None


def _decision_sort_key(item: dict[str, Any]) -> tuple[int, str]:
    rank = {"urgent": 0, "high": 1, "normal": 2, "low": 3}
    priority = rank.get(str(item.get("priority") or "normal"), 2)
    return (
        priority,
        str(item.get("created_at") or ""),
    )


def _item_text(item: dict[str, Any]) -> str:
    return str(item.get("text") or item.get("subject") or "").strip()


def _parse_stamp(raw: Any) -> datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        when = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when


def _item_stamp(item: dict[str, Any]) -> datetime | None:
    for key in ("created_at", "updated_at", "ts", "timestamp"):
        when = _parse_stamp(item.get(key))
        if when:
            return when
    return None


def _item_pr_key(item: dict[str, Any]) -> str:
    number = item.get("pr") or item.get("number") or item.get("pr_number")
    repo = str(item.get("repo") or item.get("project") or "").strip().lower()
    if isinstance(number, int):
        return f"{repo}#{number}" if repo else f"#{number}"
    text = _item_text(item)
    match = _PR_MENTION.search(text)
    if not match:
        return ""
    num = match.group("num") or match.group("named")
    slug = (match.group("slug") or match.group("label") or repo or "").lower()
    return f"{slug}#{num}" if slug else f"#{num}"


def _item_subject_key(text: str) -> str:
    cleaned = " ".join(text.lower().split())
    for hint in INBOX_STALE_HINTS:
        prefix = f"{hint}:"
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip(" -")
            break
        if cleaned.startswith(hint):
            cleaned = cleaned[len(hint) :].strip(" :-")
            break
    return cleaned


def _stale_kind(text: str) -> bool:
    lower = text.lower()
    return any(hint in lower for hint in INBOX_STALE_HINTS)


def _stale_story(text: str) -> bool:
    return text.lower().startswith(STALE_STORY_PREFIX)


def _pr_keys_from_evidence(
    evidence: Iterable[RepoEvidence] | None, *, merged: bool = False
) -> set[str]:
    keys: set[str] = set()
    for row in evidence or ():
        pulls = row.merged_prs if merged else row.open_pulls
        for pull in pulls:
            keys.add(f"#{pull.number}")
            keys.add(f"{row.repo_id}#{pull.number}")
            if row.repo_id == "aiia":
                keys.add(f"aiia#{pull.number}")
    return keys


def current_inbox_items(
    items: list[dict[str, Any]],
    *,
    now: datetime | None = None,
    resolved_prs: Iterable[str] | None = None,
    open_prs: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Drop digest rows, stale next-best/confirm-shipped, resolved PRs; dedupe."""
    clock = now or datetime.now(timezone.utc)
    if clock.tzinfo is None:
        clock = clock.replace(tzinfo=timezone.utc)
    resolved = {str(key).lower() for key in (resolved_prs or ())}
    opened = {str(key).lower() for key in (open_prs or ())}
    kept: list[dict[str, Any]] = []
    for item in items:
        text = _item_text(item)
        if not text or str(item.get("source") or "") == "digest":
            continue
        key = _item_pr_key(item).lower()
        state = str(item.get("pr_state") or item.get("state") or "").lower()
        if item.get("resolved") or state in {"merged", "closed"}:
            continue
        if key and key in resolved:
            continue
        if _stale_kind(text):
            if key and opened and key not in opened:
                continue
            stamp = _item_stamp(item)
            if stamp and clock - stamp > INBOX_STALE:
                continue
        kept.append(item)

    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    oldest = datetime.min.replace(tzinfo=timezone.utc)
    for item in sorted(kept, key=lambda row: _item_stamp(row) or oldest, reverse=True):
        token = _item_pr_key(item).lower() or _item_subject_key(_item_text(item))
        if not token or token in seen:
            continue
        seen.add(token)
        unique.append(item)
    order = {id(item): index for index, item in enumerate(items)}
    unique.sort(key=lambda item: order.get(id(item), 0))
    return unique


def choose_decisions(
    items: list[dict[str, Any]],
    *,
    products: Iterable[DigestProduct] | None = None,
    inbox_counts: dict[str, int] | None = None,
    limit: int = DECISION_LIMIT,
    now: datetime | None = None,
    resolved_prs: Iterable[str] | None = None,
    open_prs: Iterable[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int], int]:
    """Preferred current inbox rows; leftover is unused current items only.

    ``Stale story:`` backlog rows are counted separately so they can be
    summarized instead of listed as decisions.
    """
    catalog = list(products) if products is not None else load_products()
    usable = current_inbox_items(items, now=now, resolved_prs=resolved_prs, open_prs=open_prs)
    stale_count = sum(1 for item in usable if _stale_story(_item_text(item)))
    usable = [item for item in usable if not _stale_story(_item_text(item))]
    preferred = [item for item in usable if _decision_preferred(item, catalog)]
    preferred.sort(key=_decision_sort_key)
    chosen = preferred[:limit]
    leftover: dict[str, int] = {}
    chosen_ids = {id(item) for item in chosen}
    for item in usable:
        if id(item) in chosen_ids:
            continue
        source = str(item.get("source") or "inbox")
        leftover[source] = leftover.get(source, 0) + 1
    _ = inbox_counts
    return chosen, leftover, stale_count


def format_decision_lines(
    items: list[dict[str, Any]],
    *,
    products: Iterable[DigestProduct] | None = None,
    inbox_counts: dict[str, int] | None = None,
    limit: int = DECISION_LIMIT,
    now: datetime | None = None,
    resolved_prs: Iterable[str] | None = None,
    open_prs: Iterable[str] | None = None,
) -> list[str]:
    catalog = list(products) if products is not None else load_products()
    chosen, leftover, stale_count = choose_decisions(
        items,
        products=catalog,
        inbox_counts=inbox_counts,
        limit=limit,
        now=now,
        resolved_prs=resolved_prs,
        open_prs=open_prs,
    )
    lines: list[str] = []
    for item in chosen:
        product = match_product(item.get("project"), catalog)
        tag = product.id if product else str(item.get("source") or "inbox")
        lines.append(f"- {tag} · {_first_line(item.get('text'), DECISION_CHARS)}")
    leftover_total = sum(leftover.values())
    if leftover_total:
        detail = ", ".join(
            f"{count} {source}" for source, count in sorted(leftover.items()) if count
        )
        lines.append(f"- plus {leftover_total} more ({detail})")
    if stale_count:
        noun = "stale story" if stale_count == 1 else "stale stories"
        lines.append(f"- {stale_count} {noun} (backlog)")
    if not lines:
        lines.append("- none")
    return lines


def format_footer(
    *,
    agents: list[dict],
    assignments: list[dict],
    loops: dict,
    tasks: list[dict],
    date: str,
) -> list[str]:
    live = [agent for agent in agents if not agent.get("retired")]
    active = sum(1 for agent in live if agent.get("status") == "running")
    waiting_ids = {
        item.get("agent_id")
        for item in assignments
        if _agent_waiting(item) and item.get("agent_id")
    }
    waiting_ids.update(
        agent.get("id")
        for agent in live
        if str(agent.get("loop_skip_reason") or "") == "awaiting_review"
    )
    waiting = len({agent_id for agent_id in waiting_ids if agent_id})
    loop_entries = [entry for entry in loops.values() if isinstance(entry, dict)]
    loop_ok = sum(1 for entry in loop_entries if (entry.get("last_status") or "") == "ok")
    loop_other = len(loop_entries) - loop_ok
    if not loop_entries:
        loop_bit = "none"
    elif loop_other:
        loop_bit = f"{loop_ok} ok, {loop_other} other"
    else:
        loop_bit = f"{loop_ok} ok"
    failing = [task for task in tasks if task.get("last_status") == "failed"]
    if failing:
        fail_bits = []
        for task in failing[:3]:
            name = str(task.get("name") or task.get("task_id") or "task")
            reason = _first_line(str(task.get("last_result") or "").replace("FAILED: ", ""), 40)
            fail_bits.append(f"{name} ({reason})" if reason else name)
        extra = len(failing) - len(fail_bits)
        fail_bit = ", ".join(fail_bits) + (f" +{extra}" if extra else "")
    else:
        fail_bit = "none"
    combined = (
        f"Agents: {len(live)} ({active} active, {waiting} waiting review) · "
        f"Loops: {loop_bit} · Built-ins failing: {fail_bit}"
    )
    if len(combined) <= FOOTER_LINE_MAX:
        return [combined]
    return [
        f"Agents: {len(live)} ({active} active, {waiting} waiting review)",
        f"Loops: {loop_bit}",
        f"Built-ins failing: {fail_bit}",
    ][:3]


def _signals_for_product(
    product: DigestProduct,
    *,
    agents: list[dict],
    assignments: list[dict],
    date: str,
    products: list[DigestProduct],
) -> tuple[list[str], int, int]:
    mapped = [agent for agent in agents if map_agent_to_product(agent, products) is product]
    ids = {agent.get("id") for agent in mapped}
    paused = [
        str(agent.get("name") or agent.get("id")) for agent in mapped if _agent_loop_paused(agent)
    ]
    review = sum(1 for item in assignments if item.get("agent_id") in ids and _agent_waiting(item))
    review += sum(
        1 for agent in mapped if str(agent.get("loop_skip_reason") or "") == "awaiting_review"
    )
    failed = sum(
        1 for item in assignments if item.get("agent_id") in ids and _agent_failed_today(item, date)
    )
    return paused, review, failed


def _signals_for_customer(
    customer: DigestCustomer,
    *,
    agents: list[dict],
    assignments: list[dict],
    date: str,
    customers: list[DigestCustomer],
) -> tuple[list[str], int, int]:
    mapped = [agent for agent in agents if customer in map_agent_to_customers(agent, customers)]
    ids = {agent.get("id") for agent in mapped}
    paused = [
        str(agent.get("name") or agent.get("id")) for agent in mapped if _agent_loop_paused(agent)
    ]
    review = sum(1 for item in assignments if item.get("agent_id") in ids and _agent_waiting(item))
    review += sum(
        1 for agent in mapped if str(agent.get("loop_skip_reason") or "") == "awaiting_review"
    )
    failed = sum(
        1 for item in assignments if item.get("agent_id") in ids and _agent_failed_today(item, date)
    )
    return paused, review, failed


SLACK_EMOJI = {
    "blocked": "🔴",
    "waiting": "🟡",
    "shipped": "🟢",
    "clean": "🟢",
    "countdown": "🟢",
    "unmapped": "⚪",
    "unmounted": "⚪",
    "consulting": "⚪",
}


@dataclass
class MorningLine:
    """One product or customer row for Slack and the morning-note home."""

    id: str
    name: str
    kind: str
    state: str
    parts: tuple[str, ...] = ()
    waiting: str = ""
    extra: str = ""
    target: str = ""
    note: str = ""


def slack_header_date(date: str) -> str:
    try:
        when = datetime.strptime(date[:10], "%Y-%m-%d")
    except ValueError:
        return date
    return f"{when.strftime('%a')} {when.strftime('%b')} {when.day}"


def _behind_phrase(label: str, count: int, *, suffix: str = "main") -> str:
    return f"{label} {count} behind {suffix}"


def _hard_block_parts(
    evidence: RepoEvidence | None,
    *,
    paused: list[str],
    failed_agents: int,
    failing_tasks: list[str] | None = None,
    holds: Iterable[int] = (),
) -> list[str]:
    parts: list[str] = []
    if _evidence_has_pulls(evidence) and evidence is not None:
        if evidence.failing_ci:
            parts.append("CI red on main")
        held = set(holds)
        for pull in evidence.open_pulls:
            if not _pull_counts_as_blocker(pull, held):
                continue
            if _pull_conflicted(pull):
                parts.append(f"#{pull.number} conflict")
            elif _pull_checks_failing(pull):
                parts.append(f"#{pull.number} checks")
    if paused:
        if len(paused) == 1:
            parts.append(f"{paused[0]} paused")
        else:
            parts.append(f"{len(paused)} paused")
    if failed_agents:
        parts.append(f"{failed_agents} failed")
    parts.extend(f"{name} failed" for name in (failing_tasks or []))
    return parts


def _waiting_parts(
    evidence: RepoEvidence | None,
    *,
    review: int,
    drift: Iterable[DriftSignal] | None = None,
    customer_behind: tuple[str, int] | None = None,
    holds: Iterable[int] = (),
    asks: bool = True,
) -> tuple[list[str], str]:
    """Lead fragments (ready PRs / drift) and the waiting-on-you clause."""
    lead: list[str] = []
    waiting: list[str] = []
    if asks and _evidence_has_pulls(evidence) and evidence is not None:
        ready_merge = [
            pull
            for pull in evidence.open_pulls
            if not _pull_held(pull, holds) and _eric_owned_ready(pull)
        ]
        if len(ready_merge) == 1:
            lead.append(f"#{ready_merge[0].number} ready")
            waiting.append("merge")
        elif ready_merge:
            lead.append(f"{len(ready_merge)} PRs ready")
            waiting.append("merge")
    if review == 1:
        waiting.append("1 review")
    elif review:
        waiting.append(f"{review} reviews")
    for signal in drift or ():
        lead.append(_behind_phrase(signal.ref, signal.behind_main))
    if customer_behind:
        label, count = customer_behind
        lead.append(_behind_phrase("main", count, suffix=label))
    return lead, ", ".join(waiting)


def _shipped_part(evidence: RepoEvidence | None) -> str:
    if not evidence or not evidence.merged_prs:
        return ""
    parts = []
    for p in evidence.merged_prs:
        change = f"#{p.number} {_short_title(p.title, 72)}".strip()
        if p.number in evidence.verified_deployments:
            parts.append(f"verified deployed {change}")
        elif p.number in evidence.provider_deployments:
            parts.append(f"provider reported production deploy: {change}")
        else:
            parts.append(f"merged {change}; deployment not verified")
    return "; ".join(parts)


def _morning_state(
    *,
    mapped: bool = True,
    mounted: bool = True,
    hard: list[str],
    waiting: str,
    shipped: str,
    pending: bool = False,
) -> str:
    if not mapped:
        return "unmapped"
    if not mounted:
        return "unmounted"
    if hard:
        return "blocked"
    if waiting or pending:
        return "waiting"
    if shipped:
        return "shipped"
    return "clean"


def _compose_morning_note(line: MorningLine) -> str:
    if line.state == "unmapped":
        return "not mapped yet"
    if line.state == "consulting":
        return line.note or "no repo, consulting"
    if line.state == "unmounted":
        return "Checkout unavailable"
    bits = [part for part in line.parts if part]
    if line.waiting:
        bits.append(f"waiting on you: {line.waiting}")
    if line.extra:
        bits.append(line.extra)
    if not bits or (line.state in {"shipped", "clean"} and "nothing blocked" not in bits):
        bits.append("nothing blocked")
    return " · ".join(bits)


def morning_product_line(
    product: DigestProduct,
    evidence: RepoEvidence | None = None,
    *,
    paused: list[str] | None = None,
    review: int = 0,
    failed_agents: int = 0,
    failing_tasks: list[str] | None = None,
) -> MorningLine:
    paused = paused or []
    hard = _hard_block_parts(
        evidence,
        paused=paused,
        failed_agents=failed_agents,
        failing_tasks=failing_tasks,
        holds=product.holds,
    )
    drift = evidence.drift if evidence and evidence.mounted else ()
    lead, waiting = _waiting_parts(
        evidence, review=review, drift=drift, holds=product.holds, asks=product.asks
    )
    shipped = _shipped_part(evidence)
    mounted = bool(evidence and (evidence.mounted or evidence.remote))
    state = _morning_state(
        mounted=mounted,
        hard=hard,
        waiting=waiting,
        shipped=shipped if evidence and evidence.verified_deployments else "",
        pending=bool(lead),
    )
    parts: list[str] = []
    if shipped:
        parts.append(shipped)
    parts.extend(hard)
    if state != "blocked":
        parts.extend(lead)
    elif lead:
        # Ready PRs stay in the waiting clause; drift stays visible when blocked.
        parts.extend(bit for bit in lead if "behind" in bit)
    extra = _skipped_part(evidence.open_pulls if evidence else [])
    line = MorningLine(
        id=product.id,
        name=product.name,
        kind="product",
        state=state,
        parts=tuple(parts),
        waiting=waiting,
        extra=extra,
    )
    line.note = _compose_morning_note(line)
    return line


def morning_customer_line(
    customer: DigestCustomer,
    *,
    product_evidence: list[RepoEvidence] | None = None,
    customer_evidence: CustomerEvidence | None = None,
    review: int = 0,
    paused: list[str] | None = None,
    failed_agents: int = 0,
    date: str = "",
) -> MorningLine:
    if customer.consulting or customer.no_repo:
        note = customer.status_note.strip() or "no repo, consulting"
        line = MorningLine(
            id=customer.id,
            name=customer.name,
            kind="customer",
            state="consulting",
            note=note,
        )
        return line
    if not customer.mapped():
        line = MorningLine(id=customer.id, name=customer.name, kind="customer", state="unmapped")
        line.note = _compose_morning_note(line)
        return line
    paused = paused or []
    hard = _hard_block_parts(None, paused=paused, failed_agents=failed_agents)
    drift: list[DriftSignal] = []
    wanted = set(customer.drift)
    for row in product_evidence or []:
        for signal in row.drift:
            if wanted and signal.ref in wanted:
                drift.append(signal)
    behind = None
    if customer_evidence and customer_evidence.behind_main and customer_evidence.behind_main > 0:
        behind = (customer.code or customer.id, customer_evidence.behind_main)
    lead, waiting = _waiting_parts(None, review=review, drift=drift, customer_behind=behind)
    extra = phase_note(customer.phase, date)
    target = ""
    if customer.phase and customer.phase.start:
        target = f"{customer.phase.start}T09:00:00"
    state = _morning_state(
        hard=hard,
        waiting=waiting,
        shipped="",
        pending=bool(lead),
    )
    if target and state in {"clean", "shipped"}:
        state = "countdown"
    line = MorningLine(
        id=customer.id,
        name=customer.name,
        kind="customer",
        state=state,
        parts=tuple([*hard, *lead]),
        waiting=waiting,
        extra=extra,
        target=target,
    )
    line.note = _compose_morning_note(line)
    return line


def _slack_line(line: MorningLine) -> str:
    emoji = SLACK_EMOJI[line.state]
    name = escape(line.name)
    if line.state == "unmapped":
        return f"{emoji} *{name}*: not mapped yet"
    if line.state == "consulting":
        return f"{emoji} *{name}*: {escape(line.note or 'no repo, consulting')}"
    if line.state == "unmounted":
        return f"{emoji} *{name}*: {escape(line.note)}"
    bits = [escape(part) for part in line.parts if part]
    if line.waiting:
        bits.append(f"*waiting on you:* {escape(line.waiting)}")
    if line.extra:
        bits.append(escape(line.extra))
    if not bits or (line.state in {"shipped", "clean"} and "nothing blocked" not in bits):
        bits.append("nothing blocked")
    return f"{emoji} *{name}*: " + " · ".join(bits)


def slack_failure_line(
    *,
    tasks: list[dict],
    assignments: list[dict],
    date: str,
) -> str:
    failing = [task for task in tasks if task.get("last_status") == "failed"]
    if failing:
        name = str(failing[0].get("name") or failing[0].get("task_id") or "task")
        extra = f" +{len(failing) - 1}" if len(failing) > 1 else ""
        reason = _first_line(
            str(failing[0].get("last_error") or failing[0].get("last_result") or "").replace(
                "FAILED: ", "", 1
            ),
            80,
        )
        if reason:
            return f"{escape(name)} failed: {escape(reason)}{extra}"
        return f"{escape(name)} failed{extra}"
    failed = sum(1 for item in assignments if _agent_failed_today(item, date))
    if failed == 1:
        return "An agent failed today"
    if failed:
        return f"{failed} agents failed today"
    return ""


def collect_morning_lines(
    *,
    date: str,
    agents: list[dict],
    assignments: list[dict],
    repo_evidence: list[RepoEvidence] | None = None,
    products: Iterable[DigestProduct] | None = None,
    customers: Iterable[DigestCustomer] | None = None,
    include_reviews: bool = True,
    customer_evidence: list[CustomerEvidence] | None = None,
) -> tuple[list[MorningLine], list[MorningLine]]:
    catalog = list(products) if products is not None else load_products()
    roster = list(customers) if customers is not None else load_customers()
    evidence_by_mount = {row.repo_id: row for row in (repo_evidence or [])}
    customer_rows = {row.customer_id: row for row in (customer_evidence or [])}
    product_lines = []
    for product in catalog:
        paused, review, failed = _signals_for_product(
            product,
            agents=agents,
            assignments=assignments,
            date=date,
            products=catalog,
        )
        product_lines.append(
            morning_product_line(
                product,
                evidence_by_mount.get(product.mount),
                paused=paused,
                review=review if include_reviews else 0,
                failed_agents=failed,
            )
        )
    customer_lines = []
    for customer in roster:
        paused, review, failed = _signals_for_customer(
            customer,
            agents=agents,
            assignments=assignments,
            date=date,
            customers=roster,
        )
        mounts_for_customer = {
            product.mount
            for product in catalog
            if product.id in customer.products and product.mount
        }
        touched = [
            evidence_by_mount[mount] for mount in mounts_for_customer if mount in evidence_by_mount
        ]
        customer_lines.append(
            morning_customer_line(
                customer,
                product_evidence=touched,
                customer_evidence=customer_rows.get(customer.id),
                review=review if include_reviews else 0,
                paused=paused,
                failed_agents=failed,
                date=date,
            )
        )
    return product_lines, customer_lines


def morning_line_payload(line: MorningLine) -> dict[str, Any]:
    return {
        "id": line.id,
        "name": line.name,
        "kind": line.kind,
        "state": line.state,
        "note": line.note,
        "waiting": line.waiting,
        "extra": line.extra,
        "target": line.target,
    }


def morning_decision_cards(
    items: list[dict[str, Any]],
    *,
    assignments: list[dict] | None = None,
    agents: list[dict] | None = None,
    products: Iterable[DigestProduct] | None = None,
    inbox_counts: dict[str, int] | None = None,
    limit: int = DECISION_LIMIT,
    now: datetime | None = None,
    resolved_prs: Iterable[str] | None = None,
    open_prs: Iterable[str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    catalog = list(products) if products is not None else load_products()
    chosen, leftover, _stale_count = choose_decisions(
        items,
        products=catalog,
        inbox_counts=inbox_counts,
        limit=limit,
        now=now,
        resolved_prs=resolved_prs,
        open_prs=open_prs,
    )
    cards: list[dict[str, Any]] = []
    for item in chosen:
        product = match_product(item.get("project"), catalog)
        title = _first_line(item.get("text"), DECISION_CHARS)
        cards.append(
            {
                "id": str(item.get("id") or ""),
                "kind": "inbox",
                "product": product.name if product else "",
                "title": title,
                "why": _first_line(item.get("review_note") or item.get("text"), NOTE_CHARS),
                "more": str(item.get("text") or ""),
                "expected_version": "",
            }
        )
    reviews = [
        item
        for item in (assignments or [])
        if _agent_waiting(item) and str(item.get("title") or item.get("result") or "").strip()
    ]
    roster = {agent.get("id"): agent for agent in (agents or []) if isinstance(agent, dict)}
    for item in reviews:
        if len(cards) >= limit:
            break
        agent = roster.get(item.get("agent_id")) or {}
        product = map_agent_to_product(agent, catalog) if agent else None
        cards.append(
            {
                "id": str(item.get("id") or ""),
                "kind": "review",
                "product": product.name if product else "",
                "title": str(item.get("title") or "Review this work"),
                "why": _first_line(item.get("result") or item.get("objective"), NOTE_CHARS),
                "more": str(item.get("result") or item.get("objective") or ""),
                "expected_version": str(item.get("review_version") or ""),
            }
        )
    total = len(chosen) + sum(leftover.values()) + len(reviews)
    return cards[:limit], total


def _proposal_options(result: str) -> list[str] | None:
    """Return eligible options. None means this output has no proposal list."""
    proposals = re.finditer(
        r"^### [^\n]*?\*\*PR \d+: ([^*\n]+)\*\*[ \t]*$"
        r"([\s\S]*?)(?=^#{1,3} |\Z)",
        result,
        re.M,
    )
    options = None
    for proposal in proposals:
        if options is None:
            options = []
        heading, description = proposal.groups()
        title = re.search(r"^\*\*Title:\*\* *`?([^\n`]+)", description, re.M | re.I)
        if any(
            re.search(r"^(?:QA[- ]ONLY|SYNTHETIC QA)\b|\bDO NOT MERGE\s*$", label.strip(), re.I)
            for label in (heading, title[1] if title else "")
        ):
            continue
        options.append(heading.strip())
    return options


def _proposed_change(result: str) -> str:
    heading = re.match(
        r"^(?:`{3}(?:markdown|md)?[^\S\n]*\n\s*)?#{1,3} +"
        r"Proposed +(configuration|changes?|plan|schedule|approach)\b([\w &'’(),-]{0,85}) *$",
        result.strip(),
        re.I | re.M,
    )
    if not heading:
        return ""
    subject = heading[1].lower() + heading[2].rstrip()
    cadences = re.findall(
        r"^## ([\w &’'-]{1,60})[ \t]*\n[ \t\n]*- \*\*Cadence\*\*: "
        r"(daily|weekly|every \d{1,3} (?:hours?|days?|weeks?))\b",
        result,
        re.I | re.M,
    )
    if 0 < len(cadences) <= 3 and all(name.strip() in subject for name, _ in cadences):
        schedules = [
            f"{escape(name.strip())} ({frequency.lower()})" for name, frequency in cadences
        ]
        return "Review the proposed schedules for " + " and ".join(schedules) + "."
    return "Review the proposed " + escape(subject) + "."


_LEAD_PHONE = re.compile(r"(?<!\w)\+?\(?\d(?:[(). -]*\d){9,14}(?!\w)")


def _lead_text(value: str, limit: int) -> str:
    """Keep board text out of Slack's mention, link and formatting syntax."""
    text = " ".join(value.split())
    text = re.sub(
        r"<[^>]*>|\S*@\S*|(?:\w+://|www\.|\b[\w-]+\.[a-z]{2,}\b)\S*", " ", text, flags=re.I
    )
    text = _LEAD_PHONE.sub(" ", text)
    text = re.sub(r"[*_~\x60|<>\x00-\x1f\u202a-\u202e\u2066-\u2069]", " ", text)
    # Truncate before escaping, with enough room for each Slack entity.
    text = " ".join(text.split())
    limit = max(1, limit - 4 * text[:limit].count("&"))
    if len(text) > limit:
        clipped = text[: limit - 1].rsplit(" ", 1)[0].rstrip(".,/- ")
        text = (clipped or text[: limit - 1]) + "…"
    return escape(text)


def _lead_summary(signal: str, limit: int) -> str:
    # Prefer a complete thought to the beginning of the following sentence.
    first = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", " ".join(signal.split()), maxsplit=1)[0]
    return _lead_text(first if len(first) >= 32 else signal, limit)


def _lead_source(url: str) -> str:
    # Links are displayed, never fetched. Require a public-looking DNS name,
    # no userinfo or contact details, and no way to terminate the Slack link.
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    decoded = unquote(url)
    if (
        parts.scheme != "https"
        or not re.fullmatch(r"(?:[a-z0-9-]+\.)+[a-z]{2,63}(?::443)?", parts.netloc, re.I)
        or (parts.hostname or "").endswith((".local", ".internal", ".localhost", ".lan"))
        or re.search(r"[\s<>|\\@\x00-\x1f\x7f]", url)
        or re.search(r"[@<>|\r\n]|[?&](?:token|key|email|phone|signature)=", decoded, re.I)
        or _LEAD_PHONE.search(decoded)
    ):
        return ""
    return escape(url)


def lead_lines(boards: list[dict]) -> list[str]:
    """Select recent, sourced leads across workspaces without forwarding contact fields."""
    candidates = []
    for board in boards:
        tenant = board["workspaceId"]
        client = _lead_text(board["name"], 32)
        if not tenant or not client:
            continue
        for item in board["items"]:
            delivery = item.get("deliveryId") or ""
            record = item.get("accountId") or item.get("candidateId")
            source = _lead_source(item.get("source") or "")
            name = item.get("name") or ""
            org = _lead_text(name.split(" / ", 1)[0] if len(name) > 64 else name, 64)
            if not source or not org or not record:
                continue
            key = json.dumps([tenant, delivery, record], separators=(",", ":"))
            link = (
                f"https://managed-leads.vercel.app/?workspace={quote(tenant, safe='')}"
                f"#lead={quote(key, safe='')}"
            )
            stamp = _parse_stamp(item.get("date"))
            day = stamp.date().isoformat() if stamp else ""
            start = f"• *{client}* · {org} — "
            end = f" · {day or 'Undated'} · <{source}|Source> · <{link}|Review>"
            room = (LEAD_BUDGET - 2) // LEAD_LIMIT - len(start) - len(end)
            signal = _lead_summary(item.get("signal") or "", min(166, max(36, room)))
            if signal:
                candidates.append((day, tenant, key, start + signal + end))

    # Go around once before taking another lead from the same client.
    candidates.sort(key=lambda row: row[0], reverse=True)
    lines: list[str] = []
    chosen: set[str] = set()
    for _ in range(LEAD_LIMIT):
        visited: set[str] = set()
        for _, tenant, key, line in candidates:
            if tenant in visited or key in chosen or len("\n".join([*lines, line])) > LEAD_BUDGET:
                continue
            visited.add(tenant)
            chosen.add(key)
            lines.append(line)
            if len(lines) == LEAD_LIMIT:
                return lines
    return lines


def failing_test_names(output: str, *, limit: int = 3) -> list[str]:
    """Short names from pytest FAILED/ERROR lines. Skips the summary row."""
    names: list[str] = []
    seen: set[str] = set()
    for match in _FAILED_NODE.finditer(output or ""):
        nodeid = (match.group(1) or match.group(2) or "").strip()
        if not nodeid or nodeid.lower() in {"failed", "error", "errors"}:
            continue
        if " in " in nodeid:
            continue
        short = nodeid.split("::")[-1].strip() or nodeid
        if "/" in short and short.endswith(".py"):
            short = Path(short).name
        if not short or short in seen:
            continue
        seen.add(short)
        names.append(short)
        if len(names) >= limit:
            break
    return names


def _review_action(subject: str) -> str:
    text = " ".join(str(subject or "").split())
    if not text:
        return "Review this work"
    if _ACTION_VERB.match(text):
        return text
    return f"Review {text}"


def _slack_href(url: str, label: str) -> str:
    if not url:
        return label
    return f"<{url}|{label}>"


def _waited_since(stamp: Any, clock: datetime) -> timedelta | None:
    when = stamp if isinstance(stamp, datetime) else _parse_stamp(stamp)
    if when is None or when > clock:
        return None
    return clock - when


def _pull_waited(pull: PullSignal, clock: datetime) -> timedelta | None:
    return _waited_since(pull.created_at or pull.updated_at, clock)


def _age_label(waited: timedelta) -> str:
    hours = max(0, int(waited.total_seconds() // 3600))
    if hours < 1:
        return "<1h"
    if hours < 24:
        return f"{hours}h"
    return f"{hours // 24}d"


def _decision_urgency(text: str) -> int:
    lower = text.lower()
    if re.search(r"\b(legal|counsel|contract)\b", lower):
        return U_GATE
    if re.search(r"\b(spend|invoice|payment|budget)\b", lower):
        return U_GATE
    if re.search(r"\b(promote|go-live|undraft)\b", lower):
        return U_GATE
    if re.search(r"\bmerge\b", lower):
        return U_GATE
    if re.search(r"\b(decide|choose|approve)\b", lower):
        return U_DECIDE
    return U_REVIEW


def _entry_sort_key(entry: SlackEntry) -> tuple[int, float, int]:
    waited = -(entry.waited.total_seconds()) if entry.waited else 0.0
    return (entry.urgency, waited, entry.seq)


def _unique_entries(entries: list[SlackEntry], *, sort: bool = True) -> list[SlackEntry]:
    seen: set[str] = set()
    unique: list[SlackEntry] = []
    for entry in entries:
        if entry.key in seen:
            continue
        seen.add(entry.key)
        unique.append(entry)
    if sort:
        unique.sort(key=_entry_sort_key)
    return unique


def _render_entry(entry: SlackEntry) -> str:
    suffix = ""
    if entry.waited is not None:
        label = _age_label(entry.waited)
        if entry.waited >= SLACK_STALE_AFTER:
            label = f"stale {label}"
        suffix = f" · {label}"
    owner = escape(_short_title(entry.owner, 60))
    return f"• *{owner}* — {entry.action}{suffix}"


def slack_coverage_line(
    catalog: Iterable[DigestProduct],
    evidence: dict[str, RepoEvidence],
) -> str:
    """Why a watched repo is missing, plus what would fix it. Empty if nothing to do."""
    notes: list[str] = []
    for product in catalog:
        note = _coverage_note(product, evidence.get(product.mount))
        if note:
            notes.append(note)
    if not notes:
        return ""
    shown = notes[:3]
    extra = f" (+{len(notes) - 3} more)" if len(notes) > 3 else ""
    if len(shown) == 1:
        return f"Repo coverage: {shown[0]}{extra}."
    return f"Repo coverage: {'; '.join(shown)}{extra}."


def _coverage_note(product: DigestProduct, evidence: RepoEvidence | None) -> str | None:
    name = escape(_short_title(product.name, 40))
    if evidence is None:
        if not product.mount and not product.github:
            return None
        return f"{name} not read this run — mount the repo or confirm GitHub access"
    if evidence.complete:
        return None
    for code in evidence.failures:
        hint = _COVERAGE_HINTS.get(code)
        if hint:
            return f"{name}: {hint}"
    if not evidence.mounted and not evidence.remote:
        return None
    return f"{name}: evidence incomplete"


def _lead_line(
    decisions: list[SlackEntry],
    previous_keys: set[str] | None,
) -> str:
    count = len(decisions)
    if count == 0:
        return ""
    if count == 1:
        line = "1 decision needs you"
    else:
        line = f"{count} decisions need you"
    if previous_keys:
        new = sum(1 for item in decisions if item.key not in previous_keys)
        if new:
            line += f", {new} new since yesterday"
    return line


def _delta_line(current_keys: Iterable[str], previous_keys: set[str] | None) -> str:
    if not previous_keys:
        return ""
    current = set(current_keys)
    new = len(current - previous_keys)
    resolved = len(previous_keys - current)
    still = len(current & previous_keys)
    return f"Changed since yesterday: {new} new, {resolved} resolved, {still} still open."


def format_slack_digest(
    *,
    date: str,
    agents: list[dict],
    assignments: list[dict],
    loops: dict,
    tasks: list[dict],
    inbox_counts: dict[str, int],
    repo_evidence: list[RepoEvidence] | None = None,
    inbox_items: list[dict] | None = None,
    products: Iterable[DigestProduct] | None = None,
    customers: Iterable[DigestCustomer] | None = None,
    customer_evidence: list[CustomerEvidence] | None = None,
    run_counts: dict[str, int] | None = None,
    now: datetime | None = None,
    previous_keys: Iterable[str] | None = None,
    lead_lines: list[str] | None = None,
) -> str:
    """Action-first Slack summary; detailed history remains in Studio."""
    body, _keys = build_slack_digest(
        date=date,
        agents=agents,
        assignments=assignments,
        loops=loops,
        tasks=tasks,
        inbox_counts=inbox_counts,
        repo_evidence=repo_evidence,
        inbox_items=inbox_items,
        products=products,
        customers=customers,
        customer_evidence=customer_evidence,
        run_counts=run_counts,
        now=now,
        previous_keys=previous_keys,
        lead_lines=lead_lines,
    )
    return body


def build_slack_digest(
    *,
    date: str,
    agents: list[dict],
    assignments: list[dict],
    loops: dict,
    tasks: list[dict],
    inbox_counts: dict[str, int],
    repo_evidence: list[RepoEvidence] | None = None,
    inbox_items: list[dict] | None = None,
    products: Iterable[DigestProduct] | None = None,
    customers: Iterable[DigestCustomer] | None = None,
    customer_evidence: list[CustomerEvidence] | None = None,
    run_counts: dict[str, int] | None = None,
    now: datetime | None = None,
    previous_keys: Iterable[str] | None = None,
    lead_lines: list[str] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Return Slack mrkdwn and stable item keys for the day-over-day delta."""
    catalog = list(products) if products is not None else load_products()
    roster = list(customers) if customers is not None else load_customers()
    evidence = {row.repo_id: row for row in (repo_evidence or [])}
    decisions: list[SlackEntry] = []
    merge_reviews: list[SlackEntry] = []
    earlier_reports: list[SlackEntry] = []
    blockers: list[SlackEntry] = []
    drift: list[SlackEntry] = []
    moving: list[SlackEntry] = []
    merged: list[SlackEntry] = []
    deployed: list[SlackEntry] = []
    provider: list[SlackEntry] = []
    clock = now or datetime.now(timezone.utc)
    if clock.tzinfo is None:
        clock = clock.replace(tzinfo=timezone.utc)
    studio = str((_config_payload() or {}).get("studio_url") or "").rstrip("/")
    if len(studio) > 255 or not re.fullmatch(r"https://[a-zA-Z0-9.-]+(?::[0-9]+)?", studio):
        studio = ""
    prior = set(previous_keys) if previous_keys else None
    seq = 0

    def entry(
        owner: str,
        action: str,
        key: str,
        *,
        urgency: int = U_REVIEW,
        waited: timedelta | None = None,
    ) -> SlackEntry:
        nonlocal seq
        seq += 1
        return SlackEntry(
            owner=str(owner or "Studio"),
            action=action,
            key=key,
            urgency=urgency,
            waited=waited,
            seq=seq,
        )

    seen_comparisons = set()

    def add_drift(owner: str, signal: DriftSignal, fallback_slug: str) -> None:
        base = _github_branch(signal.base_ref)
        head = _github_branch(signal.head_ref)
        slug = signal.github or fallback_slug
        if not repos._GITHUB_SLUG.fullmatch(slug) or {".", ".."}.intersection(slug.split("/")):
            slug = ""
        if base and head and (slug or signal.repo_id):
            key = (slug.lower() or signal.repo_id, base, head, signal.behind_main)
            if key in seen_comparisons:
                return
            seen_comparisons.add(key)
        subject = escape(_short_title(base or signal.ref, 100))
        target = escape(_short_title(head, 100)) if head else "the default branch"
        commits = "commit" if signal.behind_main == 1 else "commits"
        message = f"{subject} is {signal.behind_main} {commits} behind {target}."
        if slug and base and head:
            compare = f"{quote(base, safe='')}...{quote(head, safe='')}"
            message += f" <https://github.com/{slug}/compare/{compare}|Compare branches>"
        elif slug:
            message += f" <https://github.com/{slug}/branches|Browse branches>"
        elif studio:
            message += f" <{studio}/#/projects|Open projects>"
        drift.append(
            entry(
                owner,
                message,
                key=f"drift:{signal.repo_id or slug}:{base or signal.ref}:{head}",
                urgency=U_DRIFT,
            )
        )

    def pull_label(product: DigestProduct, pull: PullSignal) -> str:
        number = f"#{pull.number}"
        if repos._GITHUB_SLUG.fullmatch(product.github):
            number = f"<https://github.com/{product.github}/pull/{pull.number}|{number}>"
        return f"{number} {escape(_short_title(pull.title, 180))}".rstrip()

    for task in tasks:
        if task.get("last_status") != "failed":
            continue
        result = str(task.get("last_result") or "")
        counts = re.fullmatch(
            r"FAILED: (\d+) passed, (\d+) failed, (\d+) errors",
            result,
        )
        names = failing_test_names(str(task.get("last_output") or ""))
        if counts:
            failed_n = int(counts[2])
            if names:
                listed = ", ".join(f"`{name}`" for name in names)
                extra = f" +{failed_n - len(names)} more" if failed_n > len(names) else ""
                message = f"{failed_n} failed: {listed}{extra}."
            else:
                message = f"{failed_n} tests failed ({counts[1]} passed)."
        else:
            message = "failed."
        url = ""
        if studio and task.get("task_id"):
            task_id = quote(str(task["task_id"]), safe="")
            url = f"{studio}/#/today?task={task_id}"
        action = message.rstrip(".")
        if url:
            action += ". " + _slack_href(url, "Inspect the run")
        else:
            action += "."
        blockers.append(
            entry(
                task.get("name") or "Scheduled task",
                action,
                key=f"task:{task.get('task_id') or task.get('name')}",
                urgency=U_TEST,
                waited=_waited_since(task.get("last_run"), clock),
            )
        )

    for product in catalog:
        ev = evidence.get(product.mount)
        if not ev:
            continue
        if ev.failing_ci:
            url = ""
            if repos._GITHUB_SLUG.fullmatch(product.github):
                url = f"https://github.com/{product.github}/actions?query=branch%3Amain"
            blockers.append(
                entry(
                    product.name,
                    _slack_href(url, "Investigate failing CI on main"),
                    key=f"ci:{product.id}:main",
                    urgency=U_TEST,
                )
            )
        for pull in ev.open_pulls:
            if not _pull_counts_as_blocker(pull, product.holds):
                continue
            change = pull_label(product, pull)
            waited = _pull_waited(pull, clock)
            pr_key = f"pr:{product.id}:{pull.number}"
            if _pull_conflicted(pull):
                blockers.append(
                    entry(
                        product.name,
                        f"Resolve the conflict on {change}",
                        key=f"{pr_key}:conflict",
                        urgency=U_CONFLICT,
                        waited=waited,
                    )
                )
            elif pull.checks in {"failure", "error"}:
                blockers.append(
                    entry(
                        product.name,
                        f"Fix failing checks on {change}",
                        key=f"{pr_key}:checks",
                        urgency=U_TEST,
                        waited=waited,
                    )
                )
            elif pull.mergeable_state == "unstable":
                moving.append(
                    entry(
                        product.name,
                        f"Waiting on checks for {change}",
                        key=f"{pr_key}:unstable",
                        urgency=U_MOVING,
                        waited=waited,
                    )
                )
            elif pull.mergeable_state == "blocked":
                blockers.append(
                    entry(
                        product.name,
                        f"Unblock merge of {change}",
                        key=f"{pr_key}:blocked",
                        urgency=U_UNBLOCK,
                        waited=waited,
                    )
                )
            elif pull.review_requested:
                moving.append(
                    entry(
                        product.name,
                        f"Waiting on review of {change}",
                        key=f"{pr_key}:review",
                        urgency=U_MOVING,
                        waited=waited,
                    )
                )
            elif product.asks and ev.complete and _eric_owned_ready(pull):
                merge_reviews.append(
                    entry(
                        product.name,
                        f"Merge {change}",
                        key=f"{pr_key}:merge",
                        urgency=U_GATE,
                        waited=waited,
                    )
                )
            else:
                updated = _parse_stamp(pull.updated_at)
                if updated and clock - SHIPPED_WINDOW <= updated <= clock:
                    moving.append(
                        entry(
                            product.name,
                            f"Updated {change}",
                            key=f"{pr_key}:updated",
                            urgency=U_MOVING,
                            waited=waited,
                        )
                    )
        for signal in ev.drift:
            add_drift(product.name, signal, product.github)
        for pull in ev.merged_prs:
            change = pull_label(product, pull)
            pr_key = f"pr:{product.id}:{pull.number}:merged"
            if pull.number in ev.verified_deployments:
                target = escape(_short_title(ev.verified_deployments[pull.number], 40))
                deployed.append(
                    entry(
                        product.name,
                        f"Verified live · {change} ({target})",
                        key=pr_key,
                        urgency=U_DELIVERY,
                    )
                )
            elif pull.number in ev.provider_deployments:
                target = escape(_short_title(ev.provider_deployments[pull.number], 40))
                provider.append(
                    entry(
                        product.name,
                        f"Provider reported deployment · {change} ({target})",
                        key=pr_key,
                        urgency=U_DELIVERY,
                    )
                )
            else:
                merged.append(
                    entry(
                        product.name,
                        f"Merged · {change} (deployment unverified)",
                        key=pr_key,
                        urgency=U_DELIVERY,
                    )
                )

    clients = {customer.id: customer.name for customer in roster}
    owners = {}
    paused = {}
    external_schedules = {}
    for agent in agents:
        product = map_agent_to_product(agent, catalog)
        owner = product.name if product else "Studio"
        owners[agent.get("id")] = owner
        if _agent_loop_paused(agent):
            # Legacy watch configuration records the scheduler handoff in loop_task.
            task = str(agent.get("loop_task") or "")
            if re.match(r"External GitHub Actions owns (?:the )?\w+ schedule\b", task, re.I):
                external_schedules[agent.get("id")] = _parse_stamp(agent.get("updated_at"))
                continue
            name = escape(_short_title(agent.get("name") or "Agent", 80))
            url = ""
            if studio and agent.get("id"):
                agent_id = quote(str(agent["id"]), safe="")
                url = f"{studio}/#/bots/{agent_id}"
            paused[agent.get("id")] = entry(
                owner,
                _slack_href(url, f"Review the paused schedule for {name}"),
                key=f"agent:{agent.get('id')}:paused",
                urgency=U_PAUSED,
                waited=_waited_since(agent.get("updated_at") or agent.get("last_run_at"), clock),
            )

    seen = attention.acknowledged_keys(assignments)
    for item in assignments:
        title = str(item.get("title") or "").strip().removeprefix("Next best action: ")
        if (
            item.get("dismissed_at")
            or item.get("run_ticket")
            or item.get("status") == "running"
            or re.match(
                r"^(?:Continue: )*(?:SYNTHETIC QA\b|Eval [A-Z]+-\d+\b|Weekend Test —|Tune-up smoke\b)",
                title,
                re.I,
            )
            or item.get("attention_seen")
            or (seen and attention.evidence_key(item) in seen)
        ):
            continue
        client_id = item.get("client_id")
        owner = (
            clients.get(client_id, "Client work")
            if client_id
            else owners.get(item.get("agent_id"), "Studio")
        )
        url = ""
        if studio and item.get("id"):
            assignment_id = quote(str(item["id"]), safe="")
            url = f"{studio}/#/assignments/{assignment_id}"
        check = item.get("source_kind") == "loop_check"
        subject_raw = _short_title(title or "Agent run", 120)
        if check:
            name = title.removeprefix("Check failed: ").strip()
            subject_raw = _short_title(name or "Scheduled check", 120)
        subject = escape(subject_raw)
        status = item.get("status")
        result = str(item.get("result") or "")
        waited = _waited_since(item.get("completed_at") or item.get("updated_at"), clock)
        item_key = f"assignment:{item.get('id') or item.get('agent_id') or 'item'}:{subject_raw}"
        blocker = ""
        if item.get("recovery_pending") or (
            item.get("attempt_id") and not item.get("completed_run_id")
        ):
            blocker = f"Recover the saved output for {subject}"
        elif status == "failed":
            if check:
                reasons = (
                    str(item.get("error") or "").removeprefix("check_incomplete: ").split(", ")
                )
                cause = " (GitHub timed out)" if "github_api_timeout" in reasons else ""
                blocker = f"{subject} could not complete its check{cause}. Inspect before retrying"
            else:
                blocker = f"{subject} failed. Inspect before retrying"
        elif status == "completed" and not result.strip() and title:
            blocker = f"{subject} returned no output. Inspect the run"
        elif (
            not _agent_waiting(item)
            or not title
            or (
                (check or re.match(r"(?:Assignment: )?Scheduled:", title, re.I))
                and re.match(r"^[*\s]*Verdict:[*\s]*[^\w]*Clean day\b", result, re.I)
                and not re.search(r"approval|please decide|decision needed|\?", result, re.I)
            )
        ):
            continue
        elif (
            "rfp" in title.lower()
            and "source collector" in result.lower()
            and "begin daily digest delivery" in result.lower()
            and "slack" in result.lower()
        ):
            assigned_at = _parse_stamp(item.get("completed_at") or item.get("updated_at"))
            configured_at = external_schedules.get(item.get("agent_id"))
            if assigned_at and configured_at and assigned_at < configured_at:
                continue
            blocker = (
                "Verify the RFP source collector, then decide whether to enable daily Slack alerts."
            )
        if blocker:
            blockers.append(
                entry(
                    owner,
                    _slack_href(url, blocker.rstrip(".")),
                    key=item_key,
                    urgency=U_FAIL,
                    waited=waited,
                )
            )
            paused.pop(item.get("agent_id"), None)
            continue
        proposals = _proposal_options(result)
        if proposals is not None:
            if not proposals:
                continue
            completed = _parse_stamp(item.get("completed_at"))
            if completed and clock - completed > INBOX_STALE:
                when = completed.astimezone(ZoneInfo("America/Chicago"))
                day = f"{when:%b} {when.day}"
                ask = (
                    f"Check whether the {day} proposal still needs work"
                    if len(proposals) == 1
                    else (
                        f"Check which of the {len(proposals)} proposals from {day} still need work"
                    )
                )
                earlier_reports.append(
                    entry(
                        owner,
                        _slack_href(url, ask),
                        key=item_key,
                        urgency=U_EARLIER,
                        waited=waited,
                    )
                )
                continue
            examples = ", ".join(
                f"“{escape(_short_title(option, 66))}”" for option in proposals[:2]
            )
            if len(proposals) == 1:
                message = "Decide whether to develop " + examples
            else:
                message = f"Choose which of {len(proposals)} proposals to develop"
                message += f". Options include {examples}"
            urgency = U_DECIDE
        else:
            proposed = _proposed_change(result)
            if proposed:
                message = proposed.rstrip(".")
            elif check:
                message = escape(f"Review the latest check from {subject_raw}")
            else:
                message = escape(_short_title(_review_action(subject_raw), 120))
            urgency = _decision_urgency(message)
        decisions.append(
            entry(
                owner,
                _slack_href(url, message),
                key=item_key,
                urgency=urgency,
                waited=waited,
            )
        )
    blockers.extend(paused.values())

    customer_rows = {item.customer_id: item for item in (customer_evidence or [])}
    for customer in roster:
        evidence_row = customer_rows.get(customer.id)
        if evidence_row and evidence_row.behind_main and not customer.excluded_from_releases:
            if evidence_row.comparison:
                signal = evidence_row.comparison
                slug = next((p.github for p in catalog if p.mount == signal.repo_id), "")
                add_drift(customer.name, signal, slug)
            else:
                # Older evidence retained only the count. Point at a known
                # repository when the customer maps unambiguously to one.
                slugs = {p.github for p in catalog if p.id in customer.products}
                signal = DriftSignal(
                    "", customer.branch or customer.code or customer.id, evidence_row.behind_main
                )
                add_drift(customer.name, signal, slugs.pop() if len(slugs) == 1 else "")

    candidates = inbox_items or []
    chosen, _, _ = choose_decisions(
        candidates,
        products=catalog,
        limit=len(candidates),
        now=now,
        resolved_prs=_pr_keys_from_evidence(repo_evidence, merged=True),
        open_prs=_pr_keys_from_evidence(repo_evidence),
    )
    for item in chosen:
        text = _item_text(item).removeprefix("Next best action: ").strip()
        first = _first_line(text, DECISION_CHARS)
        if "?" in text.splitlines()[0] or re.match(
            r"^(please|can you|should we|approve|review|choose|decide|merge|confirm|ship)\b",
            first,
            re.I,
        ):
            product = match_product(item.get("project"), catalog)
            # A recorded merge suggestion can outlive a PR. Use its current repo
            # status above for merge asks, including active conflicts and holds.
            if re.match(r"^(?:please )?merge\b", first, re.I) and _PR_MENTION.search(first):
                continue
            source = "slack" if item.get("source") == "slack" else "loops"
            url = f"{studio}/#/inbox?source={source}" if studio else ""
            if studio and item.get("id"):
                idea_id = quote(str(item["id"]), safe="")
                url = f"{studio}/#/inbox/{idea_id}"
            decisions.append(
                entry(
                    product.name if product else "Inbox",
                    _slack_href(url, escape(first)),
                    key=f"inbox:{item.get('id') or first}",
                    urgency=_decision_urgency(first),
                    waited=_waited_since(item.get("created_at") or item.get("updated_at"), clock),
                )
            )

    decision_rows = _unique_entries(decisions + merge_reviews)
    blocked_rows = _unique_entries(blockers + drift)
    moving_rows = _unique_entries(moving)
    earlier_rows = _unique_entries(earlier_reports)
    delivery_rows = _unique_entries(deployed + provider + merged, sort=False)
    sections = (
        ("Decisions", decision_rows),
        ("Blocked", blocked_rows),
        ("In progress", moving_rows),
        ("Earlier reports awaiting review", earlier_rows),
        ("Delivery", delivery_rows),
    )
    nonempty = [(heading, rows) for heading, rows in sections if rows]
    all_keys = tuple(item.key for _, rows in nonempty for item in rows)
    coverage = slack_coverage_line(catalog, evidence)
    more = f"<{studio}/#/note|More in Studio>" if studio else "More in Studio"
    budget = SLACK_BODY_MAX - len(coverage) - len(more) - 80
    lines = [f"*AIIA · {slack_header_date(date)}*"]
    lead = _lead_line(decision_rows, prior)
    delta = _delta_line(all_keys, prior)
    if lead or delta:
        lines.append("")
        if lead:
            lines.append(lead)
        if delta:
            lines.append(delta)
    overflow_notes: list[str] = []
    last_heading = ""
    # Optional private lead highlights keep their own cap and do not consume
    # the work-item remaining slots. Over-long rows are skipped, not the rest.
    lead_rows = [line for line in (lead_lines or []) if line.strip()]
    if lead_rows:
        heading = "Leads to review"
        heading_line = f"*{heading}*"
        if len(lead_rows) > 1:
            heading_line += f" · {len(lead_rows)} total"
        emitted = 0
        for row in lead_rows:
            if emitted >= LEAD_LIMIT:
                break
            prefix = [] if last_heading == heading else ["", heading_line]
            if len("\n".join([*lines, *prefix, row])) > budget:
                continue
            lines.extend([*prefix, row])
            emitted += 1
            last_heading = heading
        omitted = len(lead_rows) - emitted
        if omitted:
            overflow_notes.append(f"{omitted} more {heading.lower()}")
    remaining = SLACK_VISIBLE_MAX
    for index, (heading, unique) in enumerate(nonempty):
        later = len(nonempty) - index - 1
        if heading == "Decisions":
            cap = len(unique)
        else:
            cap = min(len(unique), max(0, remaining - later))
        heading_line = f"*{heading}*"
        if len(unique) > 1:
            heading_line += f" · {len(unique)} total"
        emitted = 0
        for item in unique:
            if emitted >= cap:
                break
            rendered = _render_entry(item)
            prefix = [] if last_heading == heading else ["", heading_line]
            if len("\n".join([*lines, *prefix, rendered])) > budget:
                break
            lines.extend([*prefix, rendered])
            emitted += 1
            last_heading = heading
        remaining -= emitted
        omitted = len(unique) - emitted
        if omitted:
            overflow_notes.append(f"{omitted} more {heading.lower()}")
    if len(lines) == 1 and not coverage and not overflow_notes:
        lines.extend(["", "No decisions, blockers or shipments recorded."])
    if overflow_notes:
        lines.extend(["", " · ".join([*overflow_notes, more])])
    if coverage:
        lines.extend(["", coverage])
    return "\n".join(lines), all_keys


def build_morning_note(
    *,
    date: str,
    agents: list[dict],
    assignments: list[dict],
    tasks: list[dict],
    inbox_counts: dict[str, int],
    repo_evidence: list[RepoEvidence] | None = None,
    inbox_items: list[dict] | None = None,
    products: Iterable[DigestProduct] | None = None,
    customers: Iterable[DigestCustomer] | None = None,
    customer_evidence: list[CustomerEvidence] | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    catalog = list(products) if products is not None else load_products()
    roster = list(customers) if customers is not None else load_customers()
    product_lines, customer_lines = collect_morning_lines(
        date=date,
        agents=agents,
        assignments=assignments,
        repo_evidence=repo_evidence,
        products=catalog,
        customers=roster,
        include_reviews=False,
        customer_evidence=customer_evidence,
    )
    product_agents: dict[str, list[str]] = {}
    customer_agents: dict[str, list[str]] = {}
    for agent in agents:
        if not agent.get("id"):
            continue
        product = map_agent_to_product(agent, catalog)
        if product:
            product_agents.setdefault(product.id, []).append(agent["id"])
        for customer in map_agent_to_customers(agent, roster):
            customer_agents.setdefault(customer.id, []).append(agent["id"])
    repos_by_product = {product.id: product.github for product in catalog}

    evidence = {row.repo_id: row for row in repo_evidence or []}
    mounts = {product.id: product.mount for product in catalog}

    def status_payload(line, agent_ids, github=""):
        source = evidence.get(mounts.get(line.id)) if line.kind == "product" else None
        incomplete = source is not None and not source.complete
        return {
            **morning_line_payload(line),
            "agent_ids": agent_ids,
            "incomplete": incomplete,
            "github": github if repos._GITHUB_SLUG.fullmatch(github) else "",
        }

    cards, total = morning_decision_cards(
        inbox_items or [],
        assignments=assignments,
        agents=agents,
        products=catalog,
        inbox_counts=inbox_counts,
        resolved_prs=_pr_keys_from_evidence(repo_evidence, merged=True),
        open_prs=_pr_keys_from_evidence(repo_evidence, merged=False),
    )
    return {
        "date": date,
        "products": [
            status_payload(line, product_agents.get(line.id, []), repos_by_product.get(line.id, ""))
            for line in product_lines
        ],
        "customers": [
            status_payload(line, customer_agents.get(line.id, [])) for line in customer_lines
        ],
        "decisions": cards,
        "needs_you_total": total,
        "failure": slack_failure_line(tasks=tasks, assignments=assignments, date=date) or None,
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(),
    }


def build_digest(
    *,
    date: str,
    agents: list[dict],
    assignments: list[dict],
    run_counts: dict[str, int],
    loops: dict,
    tasks: list[dict],
    inbox_counts: dict[str, int],
    repo_evidence: list[RepoEvidence] | None = None,
    inbox_items: list[dict] | None = None,
    products: Iterable[DigestProduct] | None = None,
    customers: Iterable[DigestCustomer] | None = None,
    customer_evidence: list[CustomerEvidence] | None = None,
) -> str:
    catalog = list(products) if products is not None else load_products()
    roster = list(customers) if customers is not None else load_customers()
    evidence_by_mount = {row.repo_id: row for row in (repo_evidence or [])}
    customer_rows = {row.customer_id: row for row in (customer_evidence or [])}
    lines = [f"AIIA digest {date}", ""]
    for product in catalog:
        paused, review, failed = _signals_for_product(
            product,
            agents=agents,
            assignments=assignments,
            date=date,
            products=catalog,
        )
        lines.append(
            format_product_line(
                product,
                evidence_by_mount.get(product.mount),
                paused=paused,
                review=review,
                failed_agents=failed,
            )
        )
    if roster:
        lines += ["", "Customers"]
        for customer in roster:
            paused, review, failed = _signals_for_customer(
                customer,
                agents=agents,
                assignments=assignments,
                date=date,
                customers=roster,
            )
            mounts_for_customer = {
                product.mount
                for product in catalog
                if product.id in customer.products and product.mount
            }
            touched = [
                evidence_by_mount[mount]
                for mount in mounts_for_customer
                if mount in evidence_by_mount
            ]
            lines.append(
                format_customer_line(
                    customer,
                    product_evidence=touched,
                    customer_evidence=customer_rows.get(customer.id),
                    review=review,
                    paused=paused,
                    failed_agents=failed,
                    date=date,
                )
            )
    lines += [
        "",
        "Needs a decision",
        *format_decision_lines(
            inbox_items or [],
            products=catalog,
            inbox_counts=inbox_counts,
            resolved_prs=_pr_keys_from_evidence(repo_evidence, merged=True),
            open_prs=_pr_keys_from_evidence(repo_evidence, merged=False),
        ),
    ]
    footer = format_footer(
        agents=agents, assignments=assignments, loops=loops, tasks=tasks, date=date
    )
    lines += ["", *footer]
    # run_counts kept on the signature so callers and older tests still pass it.
    _ = run_counts
    body = "\n".join(lines)
    if len(body) > MAX_BODY:
        body = body[: MAX_BODY - 1].rstrip() + "…"
    return body
