"""Unit tests for audio upload size caps and filename sanitization."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from local_brain.uploads import (
    ALLOWED_AUDIO_SUFFIXES,
    MAX_AUDIO_BYTES,
    read_audio_bytes,
    safe_audio_filename,
)


@pytest.mark.parametrize(
    "name,default,expected",
    [
        (None, "recording.m4a", "recording.m4a"),
        ("", "audio.webm", "audio.webm"),
        ("session.m4a", "recording.m4a", "session.m4a"),
        ("../../etc/passwd.m4a", "recording.m4a", "passwd.m4a"),
        ("C:\\Windows\\note.wav", "recording.m4a", "note.wav"),
        ("foo.webm\r\nX-Injected: 1", "audio.webm", "audio.webm"),
        ("notes.txt", "recording.m4a", "recording.m4a"),
        ("a" * 200 + ".mp3", "recording.m4a", "a" * 64 + ".mp3"),
        ("ok-file_1.ogg", "recording.m4a", "ok-file_1.ogg"),
        ("...hidden.flac", "recording.m4a", "hidden.flac"),
    ],
)
def test_safe_audio_filename(name, default, expected):
    assert safe_audio_filename(name, default=default) == expected
    assert safe_audio_filename(expected).endswith(tuple(ALLOWED_AUDIO_SUFFIXES))


class _FakeUpload:
    def __init__(self, data: bytes):
        self._data = data

    async def read(self, n: int = -1) -> bytes:
        if n < 0:
            return self._data
        return self._data[:n]


@pytest.mark.asyncio
async def test_read_audio_bytes_passes_small_body():
    assert await read_audio_bytes(_FakeUpload(b"abc")) == b"abc"


@pytest.mark.asyncio
async def test_read_audio_bytes_rejects_oversize():
    with pytest.raises(HTTPException) as exc:
        await read_audio_bytes(_FakeUpload(b"x" * (MAX_AUDIO_BYTES + 1)))
    assert exc.value.status_code == 413
    assert "25 MB" in exc.value.detail
