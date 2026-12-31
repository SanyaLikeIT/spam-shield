"""Limit raw ASGI requests before JSON decoding and keep responses out of caches."""

import asyncio

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_BODY = 2 * 1024 * 1024
ORIGINS = ("http://127.0.0.1:5173", "http://localhost:5173")


class BodyLimit:
    def __init__(self, app: ASGIApp, limit: int = MAX_BODY, timeout: float = 10.0):
        self.app, self.limit, self.timeout = app, limit, timeout

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def private(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["Cache-Control"] = "no-store"
                headers["X-Content-Type-Options"] = "nosniff"
            await send(message)

        async def reject(status: int, code: str) -> None:
            await JSONResponse({"error": code}, status_code=status)(scope, receive, private)

        if scope["method"] not in {"POST", "PUT", "PATCH", "DELETE"}:
            await self.app(scope, receive, private)
            return
        headers = Headers(scope=scope)
        if headers.get("origin") and headers["origin"] not in ORIGINS:
            await reject(403, "origin_denied")
            return
        limit = min(1024 * 1024, self.limit) if scope["path"] == "/review/import" else self.limit
        length = headers.get("content-length", "0")
        if not length.isascii() or not length.isdecimal() or len(length) > 12:
            await reject(400, "invalid_length")
            return
        if int(length) > limit:
            await reject(413, "request_too_large")
            return
        if headers.get("content-encoding", "identity") != "identity":
            await reject(415, "unsupported_encoding")
            return
        buffer = bytearray()
        try:
            async with asyncio.timeout(self.timeout):
                while True:
                    event = await receive()
                    if event["type"] == "http.disconnect":
                        return
                    chunk = event.get("body", b"")
                    if len(buffer) + len(chunk) > limit:
                        await reject(413, "request_too_large")
                        return
                    buffer.extend(chunk)
                    if not event.get("more_body", False):
                        break
        except TimeoutError:
            await reject(408, "body_timeout")
            return
        consumed = False

        async def replay() -> Message:
            nonlocal consumed
            if consumed:
                return await receive()
            consumed = True
            return {"type": "http.request", "body": bytes(buffer), "more_body": False}

        await self.app(scope, replay, private)
