"""
Voice API — /v1/voice/* endpoints.

POST /v1/voice/transcribe  — upload audio blob, get back text
GET  /v1/voice/status      — whether whisper model is loaded
"""

import logging

from fastapi import APIRouter, File, HTTPException, UploadFile

from local_brain.uploads import read_audio_bytes, safe_audio_filename
from local_brain.voice.transcriber import _model_size, transcribe_bytes

logger = logging.getLogger("aiia.voice.router")

router = APIRouter(prefix="/v1/voice", tags=["voice"])


@router.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    data = await read_audio_bytes(file)
    if not data:
        raise HTTPException(status_code=400, detail="Empty audio file")

    result = transcribe_bytes(
        data, filename=safe_audio_filename(file.filename, default="audio.webm")
    )
    if result.get("error") and not result.get("text"):
        raise HTTPException(status_code=503, detail=result["error"])
    return result


@router.get("/status")
async def voice_status():
    from local_brain.voice.transcriber import _model

    return {
        "model": _model_size,
        "loaded": _model is not None,
    }
