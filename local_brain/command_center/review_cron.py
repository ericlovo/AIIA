"""Optional device-local review queues. Only the scheduler can start these jobs."""

import asyncio
import json
import os
import re
import signal
import stat
from contextlib import suppress
from pathlib import Path

ROOT = Path.home() / ".config" / "managed-leads" / "studio-refill"
SLOTS = {"education": (5, 20), "procurement": (6, 5), "imaging": (6, 40), "commercial": (8, 0)}
TASKS = {f"review_{lane}": lane for lane in SLOTS}
TIMEOUT = 50 * 60
STEPS = {"setup", "control", "discovery", "validation", "review", "readback", "interrupted"}


def private(path, *, directory=False):
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    return kind(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077


def definitions():
    """An owner-only installation opts in. Labels cannot select code or arguments."""
    manifest = ROOT / "enabled.json"
    try:
        if not private(ROOT, directory=True) or not private(manifest):
            return {}
        labels = json.loads(manifest.read_bytes())
        if not isinstance(labels, dict) or set(labels) != set(SLOTS):
            return {}
        if not all(
            isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9 &.-]{1,38}", v)
            for v in labels.values()
        ):
            return {}
    except (OSError, ValueError):
        return {}
    return {
        task: {
            "name": f"{labels[lane]} daily review",
            "description": "Check public sources and refresh the review queue. Outreach stays manual.",
            "schedule_cron_hour": SLOTS[lane][0],
            "schedule_cron_minute": SLOTS[lane][1],
            "schedule_tz": "America/Chicago",
            "uses_llm": True,
        }
        for task, lane in TASKS.items()
    }


def summarize(output, code):
    """Never include a provider response, exception body or client row in task history."""
    try:
        receipt = json.loads(output) if len(output) <= 1024 else {}
    except ValueError:
        receipt = {}
    if isinstance(receipt, dict):
        if code == 0 and receipt.get("status") in ("verified", "refreshed"):
            fields = [receipt.get(key) for key in ("available", "added", "held")]
            if all(type(v) is int and 0 <= v <= 100000 for v in fields):
                available, added, held = fields
                return (
                    f"{available} for review, {added} added, {held} checks held. Manual outreach."
                )
        step = receipt.get("step")
        if isinstance(step, str) and step in STEPS:
            raise RuntimeError(f"Review stopped during {step}")
    raise RuntimeError("Review receipt unavailable")


async def run(task_id):
    if task_id not in definitions():
        raise RuntimeError("Review schedule disabled")
    script = ROOT / "run.py"
    python = ROOT.parent / "venv" / "bin" / "python"
    try:
        if not private(script):
            raise RuntimeError("Unsafe review installation")
        process = await asyncio.create_subprocess_exec(
            str(python),
            "-I",
            "-B",
            str(script),
            TASKS[task_id],
            cwd=ROOT,
            start_new_session=True,
            env={
                "PATH": "/opt/homebrew/bin:/usr/bin:/bin",
                "HOME": str(Path.home()),
                "TZ": "America/Chicago",
                "LANG": "en_US.UTF-8",
            },
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError:
        raise RuntimeError("Review runner unavailable") from None
    try:
        output, _ = await asyncio.wait_for(process.communicate(), TIMEOUT)
    except (asyncio.CancelledError, asyncio.TimeoutError) as exc:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        await process.wait()
        if isinstance(exc, asyncio.CancelledError):
            raise
        raise RuntimeError("Review exceeded time limit") from None
    return summarize(output, process.returncode)
