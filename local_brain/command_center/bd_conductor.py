"""Durable research-only conductor. Importing this module starts no work.

Every attempt reserves a measured estimate (or the full job cap in job_cap mode),
including abandoned attempts. Reservations are not refunded: this deliberately
overcounts rather than letting crashes hide spend. The in-run consume ceiling
stays the configured job_budget. The runtime defaults to replay and never sends
outreach or writes to a CRM.
"""

import hashlib
import ipaddress
import json
import math
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .bd_cadence import validate_cadence

CONFIG_PATH = Path(__file__).with_name("config") / "bd_roster.v1.json"
ACTIVE = {"leased", "running"}
TERMINAL = {"completed", "failed", "cancelled"}
RESOURCES = ("tokens", "calls", "seconds")
DEFAULT_BUDGET_DAY_TIMEZONE = "America/Chicago"
DEFAULT_LEASE_BURST_LIMIT = 1
DEFAULT_LEASE_BURST_WINDOW_SECONDS = 1800
DEFAULT_RESERVE_MODE = "measured_estimate"
DEFAULT_TOKEN_RESERVE_MODE = DEFAULT_RESERVE_MODE
DEFAULT_TOKEN_RESERVE_FLOOR = 2000
DEFAULT_TOKEN_RESERVE_ESTIMATE = 2500
# A live job makes three counted calls: the news fetch, the first Qwen screen and Jev.
DEFAULT_CALL_RESERVE_FLOOR = 3
DEFAULT_CALL_RESERVE_ESTIMATE = 3
DEFAULT_SECONDS_RESERVE_FLOOR = 30
DEFAULT_SECONDS_RESERVE_ESTIMATE = 60
RESERVE_SPEC = {
    "tokens": ("token_reserve", DEFAULT_TOKEN_RESERVE_FLOOR, DEFAULT_TOKEN_RESERVE_ESTIMATE),
    "calls": ("call_reserve", DEFAULT_CALL_RESERVE_FLOOR, DEFAULT_CALL_RESERVE_ESTIMATE),
    "seconds": (
        "seconds_reserve",
        DEFAULT_SECONDS_RESERVE_FLOOR,
        DEFAULT_SECONDS_RESERVE_ESTIMATE,
    ),
}


def _join_policy(parts):
    names = list(parts)
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


class LeaseLost(RuntimeError):
    pass


class BDConductor:
    def __init__(self, db_path, config_path=None, *, config=None, clock=time.time):
        self.path = str(db_path)
        self.clock = clock
        self.config = (
            json.loads(json.dumps(config))
            if config is not None
            else json.loads(Path(config_path or CONFIG_PATH).read_text())
        )
        self._validate_config()
        self.bots = {bot["id"]: bot for bot in self.config["bots"]}
        with self._transaction() as db:
            db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS bd_jobs (
                    id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, entity_id TEXT NOT NULL,
                    task TEXT NOT NULL, state TEXT NOT NULL, data TEXT NOT NULL,
                    UNIQUE(tenant_id, entity_id, task)
                );
                CREATE TABLE IF NOT EXISTS bd_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp REAL NOT NULL,
                    kind TEXT NOT NULL, job_id TEXT, data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS bd_controls (
                    key TEXT PRIMARY KEY, value INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS bd_budget (
                    day TEXT NOT NULL, scope TEXT NOT NULL, resource TEXT NOT NULL,
                    reserved REAL NOT NULL, PRIMARY KEY(day, scope, resource)
                );
            """)

    def _validate_config(self):
        cfg = self.config
        if cfg.get("version") != 1 or cfg.get("mode") not in {"replay", "live"}:
            raise ValueError("Version 1 and explicit replay or live mode are required")
        if not isinstance(cfg.get("schedule_enabled"), bool):
            raise ValueError("schedule_enabled must be boolean")
        if "cadence" in cfg:
            validate_cadence(cfg["cadence"])
        if "icp_dir" in cfg:
            directory = cfg["icp_dir"]
            if not isinstance(directory, str) or not directory.strip():
                raise ValueError("icp_dir must be a nonempty string")
        if "schedule_window" in cfg:
            window = cfg["schedule_window"]
            if not isinstance(window, dict) or set(window) != {"start_at", "end_at", "timezone"}:
                raise ValueError("schedule_window requires start_at, end_at and timezone")
            try:
                if not all(isinstance(value, str) and value.strip() for value in window.values()):
                    raise ValueError("Schedule window values must be strings")
                start, end = (
                    datetime.fromisoformat(window[key].replace("Z", "+00:00"))
                    for key in ("start_at", "end_at")
                )
                if start.utcoffset() is None or end.utcoffset() is None or end <= start:
                    raise ValueError("Schedule window must be timezone-aware with end after start")
                ZoneInfo(window["timezone"])
            except (ValueError, ZoneInfoNotFoundError) as exc:
                raise ValueError("Invalid timezone-aware schedule_window") from exc
        for key in ("lease_seconds", "max_attempts", "retry_backoff_seconds", "max_concurrency"):
            self._positive(cfg.get(key), key)
        if cfg["max_concurrency"] != 1:
            raise ValueError("M4 conductor requires max_concurrency=1")
        if int(cfg["max_attempts"]) != cfg["max_attempts"]:
            raise ValueError("max_attempts must be an integer")
        for key in ("global_daily_budget", "bot_daily_budget", "job_budget"):
            for resource in RESOURCES:
                self._positive(cfg.get(key, {}).get(resource), f"{key}.{resource}")
        if "budget_day_timezone" in cfg:
            zone = cfg["budget_day_timezone"]
            if not isinstance(zone, str) or not zone.strip():
                raise ValueError("budget_day_timezone must be a nonempty IANA zone")
            try:
                ZoneInfo(zone)
            except ZoneInfoNotFoundError as exc:
                raise ValueError("Invalid budget_day_timezone") from exc
        if "lease_burst_limit" in cfg:
            limit = cfg["lease_burst_limit"]
            if type(limit) is not int or limit < 1:
                raise ValueError("lease_burst_limit must be a positive integer")
        if "lease_burst_window_seconds" in cfg:
            self._positive(cfg["lease_burst_window_seconds"], "lease_burst_window_seconds")
        for resource in RESOURCES:
            prefix, _, _ = RESERVE_SPEC[resource]
            mode_key = f"{prefix}_mode"
            mode = cfg.get(mode_key, DEFAULT_RESERVE_MODE)
            if mode not in {"measured_estimate", "job_cap"}:
                raise ValueError(f"{mode_key} must be measured_estimate or job_cap")
            for key in (f"{prefix}_floor", f"{prefix}_estimate"):
                if key in cfg:
                    self._positive(cfg[key], key)
        if not isinstance(cfg.get("bots"), list) or not cfg["bots"]:
            raise ValueError("At least one configured bot is required")
        ids = set()
        for bot in cfg["bots"]:
            if not isinstance(bot, dict):
                raise ValueError("Bot must be an object")
            if not isinstance(bot.get("id"), str) or not bot["id"].strip():
                raise ValueError("Bot ID must be a nonempty string")
            if not bot.get("id") or bot["id"] in ids:
                raise ValueError("Bot IDs must be unique and nonempty")
            ids.add(bot["id"])
            if not isinstance(bot.get("tenant_id"), str) or not bot["tenant_id"].strip():
                raise ValueError("Every bot requires an exact tenant scope")
            if cfg["mode"] == "replay" and not bot["tenant_id"].startswith("synthetic-"):
                raise ValueError("Replay bots require synthetic tenants")
            if not isinstance(bot.get("enabled"), bool):
                raise ValueError("Bot enabled must be boolean")
            if bot.get("segment") not in {
                "healthcare",
                "pe-technical-diligence",
                "alumni-associations",
                "client-bd",
            }:
                raise ValueError("Unknown research segment")
            if "research_segment" in bot and (
                not isinstance(bot["research_segment"], str)
                or bot["research_segment"]
                not in {
                    "healthcare",
                    "pe-technical-diligence",
                    "alumni-associations",
                }
            ):
                raise ValueError("Unknown client research_segment")
            if "managed_leads" in bot:
                self._validate_managed_leads(cfg, bot)
            hosts = bot.get("source_allowlist", [])
            if not isinstance(hosts, list):
                raise ValueError("source_allowlist must be a list of exact hostnames")
            for host in hosts:
                if (
                    not isinstance(host, str)
                    or len(host) > 253
                    or "." not in host
                    or not all(
                        re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                        for label in host.split(".")
                    )
                    or host.endswith((".localhost", ".local", ".internal"))
                ):
                    raise ValueError("source_allowlist requires lowercase public DNS hostnames")
                try:
                    ipaddress.ip_address(host)
                except ValueError:
                    pass
                else:
                    raise ValueError("source_allowlist cannot contain IP addresses")
            schedule = bot.get("schedule")
            if not isinstance(schedule, dict) or not isinstance(schedule.get("enabled"), bool):
                raise ValueError("Bot schedule.enabled must be boolean")
            self._positive(schedule.get("interval_seconds"), "schedule.interval_seconds")
            if schedule["interval_seconds"] < 1:
                raise ValueError("Schedule interval must be at least one second")

    def _validate_managed_leads(self, cfg, bot):
        managed = bot["managed_leads"]
        if not isinstance(managed, dict):
            raise ValueError("managed_leads requires exact named string configuration")
        extra = dict(managed)
        export = extra.pop("export", None)
        if export is not None:
            self._validate_managed_leads_export(cfg, bot, export)
        required = {"base_url", "client_id_env", "token_env", "workspace_id"}
        if extra:
            if set(extra) != required or not all(
                isinstance(value, str) and value.strip() for value in extra.values()
            ):
                raise ValueError("managed_leads requires exact named string configuration")
            if (
                extra["base_url"] != "https://managed-leads.vercel.app"
                or extra["workspace_id"] != bot["tenant_id"]
            ):
                raise ValueError("Managed Leads base URL and workspace must match configured scope")
            if not all(
                re.fullmatch(r"[A-Z][A-Z0-9_]{0,100}", extra[key])
                for key in ("client_id_env", "token_env")
            ):
                raise ValueError("Managed Leads credentials must be environment variable names")
        elif export is None:
            raise ValueError("managed_leads requires exact named string configuration")

    @staticmethod
    def _validate_managed_leads_export(cfg, bot, export):
        if (
            not isinstance(export, dict)
            or set(export) != {"enabled", "credential_file"}
            or type(export.get("enabled")) is not bool
            or not isinstance(export.get("credential_file"), str)
        ):
            raise ValueError("managed_leads.export requires enabled and credential_file")
        path = export["credential_file"]
        if (
            not path.strip()
            or not Path(path).is_absolute()
            or "\x00" in path
            or any(ord(char) < 32 for char in path)
        ):
            raise ValueError("managed_leads.export credential_file must be an absolute path")
        if export["enabled"] is True:
            if cfg["mode"] != "live":
                raise ValueError("managed_leads.export can only be enabled in live mode")
            if bot["tenant_id"].startswith("synthetic-"):
                raise ValueError("managed_leads.export cannot be enabled for synthetic tenants")

    @staticmethod
    def _positive(value, name):
        if (
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be positive and finite")

    @contextmanager
    def _transaction(self):
        db = sqlite3.connect(self.path, timeout=15)
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def _event(self, db, kind, job=None, **data):
        mode = job["mode"] if job else self.config["mode"]
        details = {**data, "mode": mode, "replay_only": mode == "replay"}
        if job:
            details.update(bot_id=job["bot_id"], tenant_id=job["tenant_id"])
        return db.execute(
            "INSERT INTO bd_events(timestamp,kind,job_id,data) VALUES(?,?,?,?)",
            (self.clock(), kind, job["id"] if job else None, json.dumps(details, allow_nan=False)),
        ).lastrowid

    @staticmethod
    def _save(db, job):
        db.execute(
            "UPDATE bd_jobs SET state=?, data=? WHERE id=? AND tenant_id=?",
            (job["state"], json.dumps(job, allow_nan=False), job["id"], job["tenant_id"]),
        )

    @staticmethod
    def _get(db, job_id):
        row = db.execute("SELECT data FROM bd_jobs WHERE id=?", (job_id,)).fetchone()
        if not row:
            raise KeyError(job_id)
        return json.loads(row[0])

    @staticmethod
    def _killed(db):
        row = db.execute("SELECT value FROM bd_controls WHERE key='kill_switch'").fetchone()
        return bool(row and row[0])

    def enqueue(self, bot_id, tenant_id, entity_id, task, payload=None, mode=None):
        bot = self.bots.get(bot_id)
        if not bot or not bot["enabled"] or bot["tenant_id"] != tenant_id:
            raise ValueError("Bot must be enabled and scoped to the exact tenant")
        mode = mode or self.config["mode"]
        if mode != self.config["mode"]:
            raise ValueError("Job mode must match explicitly configured runtime mode")
        if not all(isinstance(v, str) and v.strip() for v in (entity_id, task)):
            raise ValueError("entity_id and task are required")
        now = self.clock()
        with self._transaction() as db:
            existing = db.execute(
                "SELECT data FROM bd_jobs WHERE tenant_id=? AND entity_id=? AND task=?",
                (tenant_id, entity_id, task),
            ).fetchone()
            if existing:
                return json.loads(existing[0])
            job = dict(
                id=uuid.uuid4().hex,
                bot_id=bot_id,
                tenant_id=tenant_id,
                entity_id=entity_id,
                task=task,
                payload=payload or {},
                state="queued",
                mode=mode,
                replay_only=mode == "replay",
                attempts=0,
                created_at=now,
                available_at=now,
                updated_at=now,
                lease_token=None,
                lease_until=None,
                heartbeat_at=None,
                step="queued",
            )
            db.execute(
                "INSERT INTO bd_jobs VALUES(?,?,?,?,?,?)",
                (job["id"], tenant_id, entity_id, task, "queued", json.dumps(job, allow_nan=False)),
            )
            self._event(db, "job_queued", job)
            return job

    def _retry(self, db, job, error):
        now = self.clock()
        job.update(error=str(error)[:1000], updated_at=now, lease_token=None, lease_until=None)
        if job["attempts"] < self.config["max_attempts"]:
            job.update(
                state="queued",
                step="retry_wait",
                available_at=now
                + self.config["retry_backoff_seconds"] * 2 ** (job["attempts"] - 1),
            )
            kind = "job_retried"
        else:
            job.update(state="failed", step="failed", finished_at=now)
            kind = "job_failed"
        self._save(db, job)
        self._event(db, kind, job, error=job["error"])

    def _recover(self, db):
        for row in db.execute(
            "SELECT data FROM bd_jobs WHERE state IN ('leased','running')"
        ).fetchall():
            job = json.loads(row[0])
            if job["lease_until"] <= self.clock() or job["deadline_at"] <= self.clock():
                self._retry(db, job, "Lease expired or attempt wall-time exhausted")

    def recover(self):
        with self._transaction() as db:
            self._recover(db)

    def budget_day_timezone(self):
        zone = self.config.get("budget_day_timezone")
        if isinstance(zone, str) and zone.strip():
            return zone
        cadence = self.config.get("cadence") or {}
        zone = cadence.get("timezone")
        if isinstance(zone, str) and zone.strip():
            return zone
        return DEFAULT_BUDGET_DAY_TIMEZONE

    def budget_day(self, timestamp=None):
        stamp = self.clock() if timestamp is None else timestamp
        zone = ZoneInfo(self.budget_day_timezone())
        return datetime.fromtimestamp(stamp, timezone.utc).astimezone(zone).date().isoformat()

    def _reserve_mode(self, resource):
        prefix, _, _ = RESERVE_SPEC[resource]
        return self.config.get(f"{prefix}_mode", DEFAULT_RESERVE_MODE)

    def _resource_reservation(self, resource):
        cap = self.config["job_budget"][resource]
        if self._reserve_mode(resource) != "measured_estimate":
            return cap
        prefix, default_floor, default_estimate = RESERVE_SPEC[resource]
        floor = self.config.get(f"{prefix}_floor", default_floor)
        estimate = self.config.get(f"{prefix}_estimate", default_estimate)
        return max(floor, min(cap, estimate))

    def daily_reservation(self):
        return {resource: self._resource_reservation(resource) for resource in RESOURCES}

    def _budget_policy(self):
        measured = [
            resource
            for resource in RESOURCES
            if self._reserve_mode(resource) == "measured_estimate"
        ]
        if len(measured) == len(RESOURCES):
            return (
                "Measured token, call, and seconds estimates reserved per attempt "
                "with safety floors; no refunds"
            )
        if not measured:
            return "Full caps reserved per attempt; no refunds"
        labels = {"tokens": "token", "calls": "calls", "seconds": "seconds"}
        measured_txt = _join_policy(labels[resource] for resource in measured)
        caps_txt = _join_policy(
            labels[resource] for resource in RESOURCES if resource not in measured
        )
        noun = "estimate" if len(measured) == 1 else "estimates"
        floor = "a safety floor" if len(measured) == 1 else "safety floors"
        return (
            f"Measured {measured_txt} {noun} reserved per attempt with {floor}; "
            f"{caps_txt} use full caps; no refunds"
        )

    def _burst_window(self):
        window = self.config.get("lease_burst_window_seconds", DEFAULT_LEASE_BURST_WINDOW_SECONDS)
        if isinstance(window, bool) or not isinstance(window, (int, float)) or window <= 0:
            return DEFAULT_LEASE_BURST_WINDOW_SECONDS
        return window

    def _burst_limit(self):
        limit = self.config.get("lease_burst_limit", DEFAULT_LEASE_BURST_LIMIT)
        return limit if type(limit) is int and limit >= 1 else DEFAULT_LEASE_BURST_LIMIT

    def _queued_for_bot(self, db, bot_id):
        count = 0
        now = self.clock()
        for row in db.execute("SELECT data FROM bd_jobs WHERE state='queued'"):
            queued = json.loads(row[0])
            if queued.get("bot_id") == bot_id and queued.get("available_at", 0) <= now:
                count += 1
        return count

    def _burst_full(self, db, bot_id):
        window = self._burst_window()
        since = self.clock() - window
        count = 0
        for row in db.execute(
            "SELECT data FROM bd_events WHERE kind='job_leased' AND timestamp>?",
            (since,),
        ):
            details = json.loads(row[0])
            if details.get("bot_id") == bot_id:
                count += 1
                if count >= self._burst_limit():
                    return True
        return False

    def _reserve(self, db, bot_id):
        day = self.budget_day()
        caps = self.daily_reservation()
        scopes = (
            ("global", self.config["global_daily_budget"]),
            ("bot:" + bot_id, self.config["bot_daily_budget"]),
        )
        for scope, budget in scopes:
            for resource in RESOURCES:
                row = db.execute(
                    "SELECT reserved FROM bd_budget WHERE day=? AND scope=? AND resource=?",
                    (day, scope, resource),
                ).fetchone()
                if (row[0] if row else 0) + caps[resource] > budget[resource]:
                    return False
        for scope, _ in scopes:
            for resource in RESOURCES:
                db.execute(
                    "INSERT INTO bd_budget VALUES(?,?,?,?) ON CONFLICT(day,scope,resource) DO UPDATE SET reserved=reserved+excluded.reserved",
                    (day, scope, resource, caps[resource]),
                )
        return True

    def lease(self, worker_id):
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id is required")
        with self._transaction() as db:
            self._recover(db)
            if self._killed(db):
                return None
            active = db.execute(
                "SELECT COUNT(*) FROM bd_jobs WHERE state IN ('leased','running')"
            ).fetchone()[0]
            if active >= self.config.get("max_concurrency", 1):
                return None
            rows = db.execute(
                "SELECT data FROM bd_jobs WHERE state='queued' ORDER BY rowid"
            ).fetchall()
            for row in rows:
                job = json.loads(row[0])
                bot = self.bots.get(job["bot_id"])
                if (
                    not bot
                    or not bot["enabled"]
                    or bot["tenant_id"] != job["tenant_id"]
                    or job["mode"] != self.config["mode"]
                    or job["available_at"] > self.clock()
                ):
                    continue
                if (
                    job.get("attempts", 0) == 0
                    and self._queued_for_bot(db, job["bot_id"]) > 1
                    and self._burst_full(db, job["bot_id"])
                ):
                    window = int(self.clock() // self._burst_window())
                    if job.get("burst_blocked_window") != window:
                        job.update(
                            step="lease_burst_capped",
                            burst_blocked_window=window,
                            updated_at=self.clock(),
                        )
                        self._save(db, job)
                        self._event(
                            db,
                            "lease_burst_capped",
                            job,
                            window_seconds=self._burst_window(),
                            limit=self._burst_limit(),
                            message="Per-bot lease burst cap reached; queued until the window resets",
                        )
                    continue
                if not self._reserve(db, job["bot_id"]):
                    day = self.budget_day()
                    if job.get("budget_blocked_day") != day:
                        job.update(
                            step="daily_budget_exhausted",
                            budget_blocked_day=day,
                            updated_at=self.clock(),
                        )
                        self._save(db, job)
                        self._event(
                            db,
                            "daily_budget_exhausted",
                            job,
                            day=day,
                            message="Daily reservation budget exhausted; queued until budget resets",
                        )
                    continue
                now = self.clock()
                deadline = now + self.config["job_budget"]["seconds"]
                job.update(
                    state="leased",
                    step="leased",
                    attempts=job["attempts"] + 1,
                    lease_token=uuid.uuid4().hex,
                    worker_id=worker_id,
                    lease_until=min(now + self.config["lease_seconds"], deadline),
                    deadline_at=deadline,
                    heartbeat_at=now,
                    updated_at=now,
                    reserved_budget=self.config["job_budget"],
                    used_budget={"tokens": 0, "calls": 0},
                )
                self._save(db, job)
                self._event(db, "job_leased", job)
                return job
            return None

    def _fenced(self, db, job_id, lease_token):
        job = self._get(db, job_id)
        if (
            self._killed(db)
            or job["state"] not in ACTIVE
            or not lease_token
            or job["lease_token"] != lease_token
            or job["lease_until"] <= self.clock()
            or job["deadline_at"] <= self.clock()
        ):
            raise LeaseLost("Lease expired, cancelled, stopped, or owned by another worker")
        return job

    def start(self, job_id, lease_token):
        with self._transaction() as db:
            job = self._fenced(db, job_id, lease_token)
            if job["state"] != "leased":
                raise LeaseLost("Only leased jobs can start")
            job.update(
                state="running", step="running", started_at=self.clock(), updated_at=self.clock()
            )
            self._save(db, job)
            self._event(db, "job_started", job)
            return job

    def heartbeat(self, job_id, lease_token, step=None):
        with self._transaction() as db:
            job = self._fenced(db, job_id, lease_token)
            now = self.clock()
            job.update(
                heartbeat_at=now,
                updated_at=now,
                lease_until=min(now + self.config["lease_seconds"], job["deadline_at"]),
            )
            if step:
                job["step"] = str(step)[:100]
            self._save(db, job)
            return job

    def consume(self, job_id, lease_token, *, tokens=0, calls=0):
        """Check and debit an attempt before an adapter call, never after spending."""
        with self._transaction() as db:
            job = self._fenced(db, job_id, lease_token)
            for resource, amount in (("tokens", tokens), ("calls", calls)):
                if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
                    raise ValueError("Consumption must be nonnegative integers")
                if job["used_budget"][resource] + amount > job["reserved_budget"][resource]:
                    raise ValueError("Attempt budget exhausted")
                job["used_budget"][resource] += amount
            self._save(db, job)
            return job

    def record_event(self, job_id, lease_token, kind, **data):
        with self._transaction() as db:
            job = self._fenced(db, job_id, lease_token)
            self._event(db, kind, job, **data)

    def complete(self, job_id, lease_token, result=None):
        with self._transaction() as db:
            job = self._fenced(db, job_id, lease_token)
            if job["state"] != "running":
                raise LeaseLost("Only running jobs can complete")
            job.update(
                state="completed",
                step="completed",
                result=result or {},
                finished_at=self.clock(),
                updated_at=self.clock(),
                lease_token=None,
                lease_until=None,
            )
            self._save(db, job)
            self._event(db, "job_completed", job)
            return job

    def fail(self, job_id, lease_token, error):
        with self._transaction() as db:
            job = self._fenced(db, job_id, lease_token)
            self._retry(db, job, error)
            return job

    def cancel(self, job_id):
        with self._transaction() as db:
            job = self._get(db, job_id)
            if job["state"] not in TERMINAL:
                job.update(
                    state="cancelled",
                    step="cancelled",
                    lease_token=None,
                    lease_until=None,
                    updated_at=self.clock(),
                    finished_at=self.clock(),
                )
                self._save(db, job)
                self._event(db, "job_cancelled", job)
            return job

    def set_kill_switch(self, enabled):
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be boolean")
        with self._transaction() as db:
            db.execute(
                "INSERT INTO bd_controls VALUES('kill_switch',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (int(enabled),),
            )
            if enabled:
                for row in db.execute(
                    "SELECT data FROM bd_jobs WHERE state IN ('leased','running')"
                ).fetchall():
                    job = json.loads(row[0])
                    job.update(
                        state="cancelled",
                        step="stopped",
                        lease_token=None,
                        lease_until=None,
                        updated_at=self.clock(),
                        finished_at=self.clock(),
                    )
                    self._save(db, job)
                    self._event(db, "job_cancelled", job, reason="kill_switch")
            self._event(db, "kill_switch_changed", enabled=enabled)

    def schedule_enabled(self):
        with self._transaction() as db:
            return self._schedule_enabled(db)

    def _schedule_enabled(self, db):
        row = db.execute("SELECT value FROM bd_controls WHERE key='schedule_enabled'").fetchone()
        if row is not None:
            return bool(row[0])
        return bool(self.config["schedule_enabled"])

    def set_schedule_enabled(self, enabled):
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be boolean")
        with self._transaction() as db:
            db.execute(
                "INSERT INTO bd_controls VALUES('schedule_enabled',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (int(enabled),),
            )
            self._event(db, "schedule_enabled_changed", enabled=enabled)

    def research_runs(self, bot_id, tenant_id):
        """Completed jobs for this bot and tenant; each one advances query rotation."""
        bot = self.bots.get(bot_id)
        if not bot or bot["tenant_id"] != tenant_id:
            raise ValueError("Run count requires exact configured bot and tenant")
        with self._transaction() as db:
            rows = db.execute(
                "SELECT data FROM bd_jobs WHERE tenant_id=? AND state='completed'",
                (tenant_id,),
            ).fetchall()
        return sum(1 for row in rows if json.loads(row[0])["bot_id"] == bot_id)

    def evidence_keys(self, bot_id, tenant_id):
        bot = self.bots.get(bot_id)
        if not bot or bot["tenant_id"] != tenant_id:
            raise ValueError("Evidence lookup requires exact configured bot and tenant")
        keys = set()
        with self._transaction() as db:
            rows = db.execute(
                "SELECT data FROM bd_jobs WHERE tenant_id=? AND state='completed'",
                (tenant_id,),
            ).fetchall()
            for row in rows:
                job = json.loads(row[0])
                if job["bot_id"] != bot_id:
                    continue
                result = job.get("result") or {}
                for key in result.get("reviewed_evidence", []):
                    if isinstance(key, str) and re.fullmatch(r"[a-f0-9]{64}", key):
                        keys.add(key)
                for item in result.get("withheld", []):
                    key = item.get("evidence_key") if isinstance(item, dict) else None
                    if isinstance(key, str) and re.fullmatch(r"[a-f0-9]{64}", key):
                        keys.add(key)
                for packet in result.get("packets", []):
                    key = packet.get("evidence_key")
                    if isinstance(key, str) and key:
                        keys.add(key)
                        continue
                    source_url = packet.get("source_url")
                    source_hash = (packet.get("provenance") or {}).get("source_hash")
                    if (
                        isinstance(source_url, str)
                        and source_url
                        and isinstance(source_hash, str)
                        and source_hash
                    ):
                        keys.add(
                            hashlib.sha256((source_url + "\0" + source_hash).encode()).hexdigest()
                        )
        return sorted(keys)

    def configured_scope(self):
        return json.dumps({bot_id: bot["tenant_id"] for bot_id, bot in self.bots.items()})

    @staticmethod
    def packet_at(job, index):
        result = job.get("result") or {}
        packets = result.get("packets", [result] if result.get("organization") else [])
        if (
            job["state"] != "completed"
            or type(index) is not int
            or not 0 <= index < len(packets)
            or not isinstance(packets[index], dict)
            or not packets[index].get("organization")
        ):
            raise ValueError("Review requires a completed proposal packet")
        return packets[index]

    def write_review(self, db, job, index, status):
        review = {"status": status, "updated_at": self.clock()}
        job.setdefault("packet_reviews", {})[str(index)] = review
        self._save(db, job)
        return self._event(
            db,
            "packet_reviewed",
            job,
            packet_index=index,
            review_status=status,
            message="Local research triage updated; no outreach or CRM action",
        )

    def record_export(self, job_id, index, result):
        if not isinstance(result, dict):
            raise ValueError("Invalid export result")
        status = result.get("status")
        if status not in {"exported", "export_failed", "egress_denied"}:
            raise ValueError("Invalid export status")
        with self._transaction() as db:
            job = self._get(db, job_id)
            self.packet_at(job, index)
            record = {"status": status, "updated_at": self.clock()}
            extra = {"packet_index": index, "export_status": status}
            if status == "exported":
                receipt_id = result.get("receipt_id")
                if (
                    not isinstance(receipt_id, str)
                    or not receipt_id.strip()
                    or len(receipt_id) > 64
                ):
                    raise ValueError("exported result requires receipt_id")
                record["receipt_id"] = receipt_id
                extra["receipt_id"] = receipt_id
                if "replayed" in result:
                    record["replayed"] = bool(result["replayed"])
                    extra["replayed"] = record["replayed"]
                kind = "packet_exported"
                message = "Shadow export recorded; no outreach or promotion"
            else:
                kind = "packet_export_failed"
                message = "Shadow export failed; will retry"
            job.setdefault("packet_exports", {})[str(index)] = record
            self._save(db, job)
            return self._event(db, kind, job, message=message, **extra)

    def set_packet_review(self, job_id, index, status):
        if status not in {"human_review_required", "research_next", "watch", "dismissed"}:
            raise ValueError("Invalid proposal review status")
        with self._transaction() as db:
            row = db.execute(
                """SELECT j.data FROM bd_jobs j JOIN json_each(?) scope
                     ON j.tenant_id=scope.value AND json_extract(j.data,'$.bot_id')=scope.key
                   WHERE j.id=? AND j.tenant_id=json_extract(j.data,'$.tenant_id')""",
                (self.configured_scope(), job_id),
            ).fetchone()
            if not row:
                raise KeyError(job_id)
            job = json.loads(row[0])
            self.packet_at(job, index)
            self.write_review(db, job, index, status)
            return job["packet_reviews"][str(index)]

    def events(self, after_id=0, limit=200):
        with self._transaction() as db:
            rows = db.execute(
                "SELECT id,timestamp,kind,job_id,data FROM bd_events WHERE id>? ORDER BY id LIMIT ?",
                (after_id, min(max(int(limit), 1), 1000)),
            ).fetchall()
            return [
                dict(id=r[0], timestamp=r[1], kind=r[2], job_id=r[3], **json.loads(r[4]))
                for r in rows
            ]

    def snapshot(self):
        with self._transaction() as db:
            self._recover(db)
            jobs = [
                json.loads(r[0]) for r in db.execute("SELECT data FROM bd_jobs ORDER BY rowid DESC")
            ]
            budgets = [
                dict(day=r[0], scope=r[1], resource=r[2], reserved=r[3])
                for r in db.execute("SELECT day,scope,resource,reserved FROM bd_budget")
            ]
            for job in jobs:
                job.pop("lease_token", None)
            bots = []
            for bot in self.bots.values():
                counts = {
                    state: sum(j["bot_id"] == bot["id"] and j["state"] == state for j in jobs)
                    for state in ("queued", "leased", "running", "completed", "failed", "cancelled")
                }
                bots.append({**bot, "counts": counts, "budget": self.config["bot_daily_budget"]})
            return dict(
                mode=self.config["mode"],
                replay_only=self.config["mode"] == "replay",
                schedule_enabled=self._schedule_enabled(db),
                cadence=self.config.get("cadence"),
                kill_switch=self._killed(db),
                bots=bots,
                jobs=jobs,
                budgets=budgets,
                budget_policy=self._budget_policy(),
                budget_day_timezone=self.budget_day_timezone(),
                timestamp=self.clock(),
            )
