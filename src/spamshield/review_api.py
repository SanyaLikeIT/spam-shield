"""Session capabilities travel in request headers, never in URLs."""

import asyncio
import time
from typing import TYPE_CHECKING, Annotated

import psycopg
from fastapi import APIRouter, Body, Header, HTTPException, Response

from .inference import Choice, Language, Runtime
from .records import Record, Task
from .review import MAX_FILE, File, Operation, Review, Sessions, State, score_csv
from .settings import Device

if TYPE_CHECKING:
    from .api import Worker

SessionKey = Annotated[str, Header(alias="X-Review-Session", pattern=r"^[a-f0-9]{32}$")]
DeletionKey = Annotated[str, Header(alias="X-Review-Key", pattern=r"^[a-f0-9]{32}$")]


class Imported(Record):
    session: str
    state: State
    elapsed_ms: float


class Consent(Record):
    consent: bool


def routes(runtime: Runtime, worker: "Worker", sessions: Sessions) -> APIRouter:
    from .database import erase, persist

    router = APIRouter(prefix="/review")

    def get(key: str) -> Review:
        try:
            return sessions.get(key)
        except KeyError:
            raise HTTPException(404, "session_expired") from None

    @router.post("/import")
    async def upload(
        task: Task,
        model: str,
        device: Device,
        language: Language,
        data: Annotated[bytes, Body(media_type="text/csv")],
    ) -> Imported:
        if len(data) > MAX_FILE:
            raise HTTPException(413, "file_too_large")
        start = time.perf_counter()
        predictions = await worker.execute(
            lambda: score_csv(
                runtime, data, Choice(task=task, model=model, device=device), language
            )
        )
        try:
            key = sessions.create(predictions)
        except OverflowError:
            raise HTTPException(429, "session_capacity") from None
        return Imported(
            session=key, state=get(key).state(), elapsed_ms=(time.perf_counter() - start) * 1000
        )

    @router.get("")
    async def read(session: SessionKey) -> State:
        return get(session).state()

    @router.post("/action")
    async def act(session: SessionKey, op: Operation) -> State:
        try:
            return get(session).apply(op)
        except ValueError:
            raise HTTPException(409, "invalid_action") from None

    @router.get("/export/{filename}")
    async def export(session: SessionKey, filename: File) -> Response:
        return Response(
            get(session).export(filename),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @router.delete("", status_code=204)
    async def close(session: SessionKey) -> Response:
        get(session)
        del sessions.active[session]
        return Response(status_code=204)

    @router.post("/save")
    async def save(session: SessionKey, key: DeletionKey, consent: Consent) -> dict[str, int]:
        if not consent.consent:
            raise HTTPException(403, "consent_required")
        rows = list(get(session).rows.values())
        try:
            return {"saved": await asyncio.to_thread(persist, key, rows)}
        except psycopg.errors.UniqueViolation:
            raise HTTPException(409, "key_already_used") from None
        except psycopg.Error:
            raise HTTPException(503, "storage_unavailable") from None
        except ValueError:
            raise HTTPException(409, "no_decisions") from None

    @router.delete("/saved")
    async def delete(key: DeletionKey) -> dict[str, int]:
        try:
            return {"deleted": await asyncio.to_thread(erase, key)}
        except psycopg.Error:
            raise HTTPException(503, "storage_unavailable") from None

    return router
