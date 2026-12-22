"""Operator-local conductor API. Tenant scope comes only from versioned config."""

import asyncio
import hashlib
import json
import os
import sqlite3
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi import Path as APIPath
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from . import bd_desk
from .bd_conductor import BDConductor
from .bd_pipeline import DataUnavailable, PublicExcerpt, load_public_excerpt
from .bd_service import BDService


class SourceImport(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    bot_id: str = Field(min_length=1, max_length=100)
    source: PublicExcerpt


class KillControl(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: StrictBool


class ReviewControl(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["human_review_required", "research_next", "watch", "dismissed"]


class DeskDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    expected_tenant_id: str = Field(min_length=1, max_length=200)
    status: Literal["research_next", "watch", "dismissed"]


class ScheduleControl(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: StrictBool


class ShadowControl(BaseModel):
    model_config = ConfigDict(extra="forbid")


def same_origin(request: Request):
    origin = request.headers.get("origin")
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "same_origin_required")
    if origin and urlsplit(origin).netloc != request.headers.get("host"):
        raise HTTPException(403, "same_origin_required")


def create_router(factory=None):
    instance = None

    def service():
        nonlocal instance
        if instance is None:
            if factory:
                instance = factory()
            else:
                path = Path(
                    os.getenv(
                        "AIIA_BD_DATABASE",
                        str(Path(__file__).parent / "bd_data" / "conductor.sqlite3"),
                    )
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                instance = BDService(BDConductor(path, os.getenv("AIIA_BD_CONFIG")))
        return instance

    @asynccontextmanager
    async def lifespan(app):
        await ready()
        try:
            yield
        finally:
            if instance:
                await instance.stop()

    router = APIRouter(prefix="/api/bd", tags=["bd"], lifespan=lifespan)

    async def ready():
        try:
            result = service()
            await result.start()
            return result
        except (OSError, sqlite3.Error, ValueError) as exc:
            raise HTTPException(503, "bd_storage_or_configuration_unavailable") from exc

    # The snapshot loads every job and takes the SQLite write lock, so it must
    # never run on the event loop: one slow read there stalls every Studio
    # request. The live stream also shares one snapshot per second across all
    # open tabs instead of rebuilding it once per tab.
    stream_cache = {"at": 0.0, "body": None}
    stream_lock = asyncio.Lock()

    async def fresh_snapshot(current):
        return await asyncio.to_thread(current.snapshot)

    async def stream_snapshot(current):
        async with stream_lock:
            if stream_cache["body"] is None or time.monotonic() - stream_cache["at"] >= 1:
                body = json.dumps(await fresh_snapshot(current), separators=(",", ":"))
                stream_cache.update(at=time.monotonic(), body=body)
            return stream_cache["body"]

    def changed():
        stream_cache["body"] = None

    @router.get("/desk")
    def desk(current: BDService = Depends(service)):
        return bd_desk.desk_packets(current)

    @router.get("/record")
    def record(current: BDService = Depends(service)):
        return bd_desk.record_list(current.store)

    @router.get("/record/{receipt_id}")
    def record_detail(
        receipt_id: Annotated[int, APIPath(gt=0, le=2**63 - 1)],
        current: BDService = Depends(service),
    ):
        try:
            return bd_desk.record_detail(current, receipt_id)
        except KeyError as exc:
            raise HTTPException(404, "receipt_not_found") from exc

    @router.post("/desk/{bot_id}/{job_id}/{index}/review", dependencies=[Depends(same_origin)])
    def decide(
        bot_id: str,
        job_id: str,
        index: int,
        body: DeskDecision,
        current: BDService = Depends(service),
    ):
        try:
            return bd_desk.decide(
                current, bot_id, job_id, index, body.expected_tenant_id, body.status
            )
        except KeyError as exc:
            raise HTTPException(404, "packet_not_found") from exc
        except ValueError as exc:
            raise HTTPException(409, "packet_changed") from exc

    @router.get("/snapshot")
    async def snapshot(current: BDService = Depends(ready)):
        return await fresh_snapshot(current)

    @router.post("/shadow", dependencies=[Depends(same_origin)])
    async def shadow(body: ShadowControl, current: BDService = Depends(ready)):
        try:
            job_ids = await asyncio.to_thread(current.enqueue_cycle, shadow=True)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        changed()
        return {"job_ids": job_ids, "mode": "replay"}

    @router.post("/sources", status_code=202, dependencies=[Depends(same_origin)])
    async def import_source(body: SourceImport, current: BDService = Depends(ready)):
        store = current.store
        if store.config["mode"] != "live":
            raise HTTPException(409, "source_import_requires_live_mode")
        bot = store.bots.get(body.bot_id)
        if not bot or not bot["enabled"]:
            raise HTTPException(404, "enabled_bot_not_found")
        if bot.get("kind") != "segment" or bot.get("segment") == "client-bd":
            raise HTTPException(409, "managed_leads_tenant_api_unavailable")
        if store.snapshot()["kill_switch"]:
            raise HTTPException(409, "conductor_stopped")
        payload = body.source.model_dump()
        try:
            load_public_excerpt(payload, bot.get("source_allowlist", []))
        except ValueError as exc:
            code = exc.code if isinstance(exc, DataUnavailable) else "invalid_public_source"
            raise HTTPException(422, code) from None
        entity = hashlib.sha256(
            (payload["url"] + "\0" + payload["source_hash"]).encode()
        ).hexdigest()
        queued = store.enqueue(
            bot["id"],
            bot["tenant_id"],
            entity,
            "public-source-research",
            payload={"public_source": payload},
            mode="live",
        )
        return {
            "job_id": queued["id"],
            "tenant_id": bot["tenant_id"],
            "mode": "live",
            "source_kind": "imported_primary_excerpt",
        }

    @router.post("/kill-switch", dependencies=[Depends(same_origin)])
    async def kill(body: KillControl, current: BDService = Depends(ready)):
        # Stays on the loop: stopping cancels the active asyncio task, which is not thread-safe.
        current.set_kill_switch(body.enabled)
        changed()
        return await fresh_snapshot(current)

    @router.post("/schedule", dependencies=[Depends(same_origin)])
    async def schedule(body: ScheduleControl, current: BDService = Depends(ready)):
        await asyncio.to_thread(current.set_schedule_enabled, body.enabled)
        changed()
        return await fresh_snapshot(current)

    @router.post("/packets/{job_id}/{index}/review", dependencies=[Depends(same_origin)])
    async def review(
        job_id: str, index: int, body: ReviewControl, current: BDService = Depends(ready)
    ):
        try:
            await asyncio.to_thread(current.store.set_packet_review, job_id, index, body.status)
        except KeyError as exc:
            raise HTTPException(404, "packet_not_found") from exc
        except ValueError as exc:
            raise HTTPException(409, "packet_not_reviewable") from exc
        changed()
        return await fresh_snapshot(current)

    @router.get("/events")
    async def events(request: Request, current: BDService = Depends(ready)):
        async def stream():
            previous = None
            while not await request.is_disconnected():
                snapshot = await stream_snapshot(current)
                if snapshot != previous:
                    yield f"event: snapshot\ndata: {snapshot}\n\n"
                    previous = snapshot
                else:
                    yield ": heartbeat\n\n"
                await asyncio.sleep(1)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )

    return router
