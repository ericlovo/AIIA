"""Shared limits for Brain audio uploads.

Journal ingest, local voice transcription, and the iCloud watcher all accept
raw audio from a client. Cap size and sanitize the filename before the bytes
hit Groq, faster-whisper, or a tempfile suffix.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException, UploadFile

# Groq Whisper rejects bodies over 25 MB; keep the same cap locally so a
# huge upload fails here instead of after a full read + round trip.
MAX_AUDIO_BYTES = 25 * 1024 * 1024
ALLOWED_AUDIO_SUFFIXES = frozenset({".m4a", ".mp3", ".mp4", ".wav", ".webm", ".ogg", ".flac"})


def safe_audio_filename(name: str | None, *, default: str = "recording.m4a") -> str:
    """Return a basename with an allowlisted audio suffix.

    Drops directories, control characters, and unknown extensions so the
    name is safe in multipart form fields and tempfile suffixes.
    """
    default_suffix = Path(default).suffix.lower()
    if default_suffix not in ALLOWED_AUDIO_SUFFIXES:
        default = "recording.m4a"

    if not name:
        return default

    base = Path(name.replace("\\", "/")).name
    base = "".join(ch for ch in base if ch.isprintable() and ch not in ":")
    suffix = Path(base).suffix.lower()
    if suffix not in ALLOWED_AUDIO_SUFFIXES:
        return default
    stem = "".join(ch for ch in Path(base).stem if ch.isalnum() or ch in "-_.")[:64]
    stem = stem.strip("._-") or "recording"
    return f"{stem}{suffix}"


async def read_audio_bytes(upload: UploadFile) -> bytes:
    """Read an upload, aborting above MAX_AUDIO_BYTES.

    Callers still check for empty bodies so they can keep their existing
    error strings.
    """
    data = await upload.read(MAX_AUDIO_BYTES + 1)
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="audio exceeds 25 MB limit")
    return data
