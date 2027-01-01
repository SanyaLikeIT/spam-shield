"""Loopback HTTP interface to the same explicit model choices as the CLI."""

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, Literal, TypeVar

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import Field, model_validator
from starlette.exceptions import HTTPException as HTTPError
from starlette.requests import Request as HTTPRequest

from .drift import Reference
from .inference import Choice, Message, Prediction, Request, Runtime, Unavailable, models
from .limits import ORIGINS, BodyLimit
from .records import Digest, Record, Report, Run, Task
from .registry import current
from .review import Sessions
from .review_api import routes
from .settings import Device, Execution
from .telemetry import HTTPMetrics, Telemetry
from .vault import storage

T = TypeVar("T")


class Batch(Record):
    items: list[Request] = Field(min_length=1, max_length=1000)


class Compare(Record):
    message: Message
    choices: list[Choice] = Field(min_length=2, max_length=8)

    @model_validator(mode="after")
    def unique(self) -> "Compare":
        if len(set(self.choices)) != len(self.choices):
            raise ValueError("Duplicate comparison")
        return self


class Explanation(Request):
    method: Literal["linear", "shap", "lime", "masking"]


class SingleResult(Record):
    prediction: Prediction
    elapsed_ms: float


class GroupResult(Record):
    predictions: list[Prediction]
    elapsed_ms: float


class Explained(SingleResult):
    method: str
    attribution: dict[str, Any]


class ModelInfo(Record):
    name: str
    version: Digest
    task: Task
    family: str
    method: str
    format: str
    revision: str | None
    languages: list[str]
    devices: list[Device]
    available_devices: list[Device]
    research_only: list[Device]
    parameters: int
    bytes: int
    limit: int
    explanations: list[str]


class Inventory(Record):
    models: list[ModelInfo]
    unavailable_tasks: list[Task]


class Aggregate(Record):
    task: Task
    run: Digest
    partition: Literal["synthetic"] = "synthetic"
    metrics: dict[str, float]


def selection(request: Request) -> Choice:
    return Choice(task=request.task, model=request.model, device=request.device)


def grouped(runtime: Runtime, requests: list[Request]) -> GroupResult:
    start = time.perf_counter()
    groups: dict[Choice, list[int]] = {}
    for i, request in enumerate(requests):
        groups.setdefault(selection(request), []).append(i)
    output: dict[int, Prediction] = {}
    for choice, indices in groups.items():
        scores = runtime.predict(choice, [requests[i].message for i in indices])
        output.update(zip(indices, scores, strict=True))
    return GroupResult(
        predictions=[output[i] for i in range(len(requests))],
        elapsed_ms=(time.perf_counter() - start) * 1000,
    )


class Worker:
    """Hold the slot until the actual thread exits, including after a client timeout."""

    def __init__(self, timeout: float):
        self.timeout = timeout
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
        self.gate = asyncio.Lock()
        self.waiting = 0
        self.stalled = False

    @property
    def busy(self) -> bool:
        return self.gate.locked()

    async def execute(self, fn: Callable[[], T]) -> T:
        if self.waiting >= 7 or self.stalled:
            raise HTTPException(429, "busy")
        deadline = time.monotonic() + self.timeout
        self.waiting += 1
        try:
            async with asyncio.timeout(min(2.0, self.timeout)):
                await self.gate.acquire()
        except TimeoutError:
            raise HTTPException(429, "busy") from None
        finally:
            self.waiting -= 1
        try:
            future = asyncio.get_running_loop().run_in_executor(self.pool, fn)
        except RuntimeError:
            self.gate.release()
            raise HTTPException(503, "inference_unavailable") from None

        def release(done: asyncio.Future[T]) -> None:
            self.stalled = False
            self.gate.release()
            if not done.cancelled():
                done.exception()

        future.add_done_callback(release)
        try:
            return await asyncio.wait_for(
                asyncio.shield(future), max(0.0, deadline - time.monotonic())
            )
        except TimeoutError:
            self.stalled = not future.done()
            raise HTTPException(504, "inference_timeout") from None
        except Unavailable:
            raise HTTPException(503, "model_unavailable") from None
        except ValueError:
            raise HTTPException(422, "unsupported_request") from None
        except Exception:
            raise HTTPException(500, "inference_failed") from None


def aggregate(task: Task) -> Aggregate:
    base = storage()
    try:
        run = Run.model_validate_json((base / "benchmark" / task / "run.json").read_bytes())
        catalog, folder = current(task)
        if run.inputs["registry"] != folder.name or run.stage != "benchmark" or run.task != task:
            raise ValueError("Incompatible benchmark")
        paths = sorted((base / "reports" / run.key).glob("*.json"))
        if not paths:
            raise ValueError("Missing report")
        report = Report.model_validate_json(paths[0].read_bytes())
        if report.run != run or report.failures:
            raise ValueError("Incomplete report")
        keys = {
            f"{m.name}.{device}.{metric}"
            for m in catalog.models
            for device in m.devices
            for metric in ("cold_ms", "1.p50_ms", "1.p95_ms", "8.rows_per_second")
        }
        return Aggregate(
            task=task,
            run=run.key,
            metrics={k: v for k, v in report.metrics.items() if k in keys and v is not None},
        )
    except (OSError, ValueError, KeyError):
        raise HTTPException(404, "results_unavailable") from None


def create_app(settings: Execution, *, timeout: float = 120.0) -> FastAPI:
    telemetry = Telemetry(Reference.load())
    runtime = Runtime(settings, telemetry)
    worker = Worker(timeout)
    sessions = Sessions()

    async def cleanup() -> None:
        while True:
            await asyncio.sleep(30)
            sessions.expire()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        cleanup_task = asyncio.create_task(cleanup())
        try:
            yield
        finally:
            cleanup_task.cancel()
            await asyncio.gather(cleanup_task, return_exceptions=True)
            sessions.active.clear()
            await asyncio.to_thread(worker.pool.shutdown)
            runtime.unload()

    app = FastAPI(
        title="SpamShield", version="1.0", lifespan=lifespan, docs_url=None, redoc_url=None
    )
    app.state.worker = worker
    app.include_router(routes(runtime, worker, sessions))
    app.add_middleware(BodyLimit)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(ORIGINS),
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-Review-Session", "X-Review-Key"],
    )

    app.add_middleware(HTTPMetrics, telemetry=telemetry)

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(telemetry.render(), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.exception_handler(RequestValidationError)
    async def invalid(_: HTTPRequest, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"error": "invalid_request"}, status_code=422)

    @app.exception_handler(HTTPError)
    async def error(_: HTTPRequest, exc: HTTPError) -> JSONResponse:
        code = exc.detail if isinstance(exc, HTTPException) else "request_failed"
        return JSONResponse({"error": code}, status_code=exc.status_code)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/models")
    def inventory() -> Inventory:
        return Inventory.model_validate(models(settings))

    @app.get("/ready")
    def ready() -> dict[str, str]:
        if not any(m.available_devices for m in inventory().models):
            raise HTTPException(503, "models_unavailable")
        return {"status": "ready"}

    @app.get("/results/{task}")
    def results(task: Task) -> Aggregate:
        return aggregate(task)

    @app.post("/predict")
    async def predict(request: Request) -> SingleResult:
        def score() -> SingleResult:
            start = time.perf_counter()
            prediction = runtime.one(request)
            return SingleResult(
                prediction=prediction, elapsed_ms=(time.perf_counter() - start) * 1000
            )

        return await worker.execute(score)

    @app.post("/batch")
    async def batch(request: Batch) -> GroupResult:
        return await worker.execute(lambda: grouped(runtime, request.items))

    @app.post("/compare")
    async def compare(request: Compare) -> GroupResult:
        rows = [
            Request(**choice.model_dump(), message=request.message) for choice in request.choices
        ]
        return await worker.execute(lambda: grouped(runtime, rows))

    @app.post("/explain")
    async def explain(request: Explanation) -> Explained:
        def evaluate() -> Explained:
            start = time.perf_counter()
            model = runtime.get(selection(request))
            prediction = model.predict([request.message])[0]
            attribution = model.explain(request.message, request.method)
            return Explained(
                prediction=prediction,
                method=request.method,
                attribution=attribution,
                elapsed_ms=(time.perf_counter() - start) * 1000,
            )

        return await worker.execute(evaluate)

    return app


def serve(settings: Execution, port: int) -> None:
    import uvicorn

    uvicorn.run(
        create_app(settings),
        host="127.0.0.1",
        port=port,
        access_log=False,
        proxy_headers=False,
        limit_concurrency=32,
    )
