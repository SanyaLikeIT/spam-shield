import asyncio
import json
import subprocess
import sys
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

import httpx
import pytest
from fastapi import HTTPException

from spamshield.api import Worker, create_app
from spamshield.limits import MAX_BODY, ORIGINS
from spamshield.settings import Execution

CPU = Execution(42, 2, 0)
CHOICE = {"model": "test_svc", "task": "sms", "device": "cpu"}
MARKER = "private_synthetic_7e21"
PAYLOAD = {**CHOICE, "message": {"language": "en", "text": "orange blossom " + MARKER}}


@asynccontextmanager
async def client() -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(CPU)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as http,
    ):
        yield http


def test_contract_and_cli_parity(local_models: Path, caplog: pytest.LogCaptureFixture) -> None:
    actual = subprocess.run(
        [sys.executable, "-m", "spamshield", "predict"],
        input=json.dumps(PAYLOAD),
        capture_output=True,
        check=True,
        text=True,
    )
    expected = json.loads(actual.stdout)["prediction"]

    async def run() -> None:
        async with client() as http:
            assert (await http.get("/health")).status_code == 200
            assert (await http.get("/ready")).status_code == 200
            assert len((await http.get("/models")).json()["models"]) == 2
            assert (await http.get("/results/sms")).status_code == 404
            schema = (await http.get("/openapi.json")).json()
            assert {"/predict", "/compare", "/explain", "/batch", "/results/{task}"} <= set(
                schema["paths"]
            )
            response = await http.post("/predict", json=PAYLOAD)
            assert response.headers["cache-control"] == "no-store"
            assert response.json()["prediction"] == expected
            other = {**PAYLOAD, "model": "test_nb"}
            batch = await http.post("/batch", json={"items": [PAYLOAD, other, PAYLOAD]})
            assert batch.status_code == 200
            left, middle, right = batch.json()["predictions"]
            assert left == right == expected and middle["model"] == "test_nb"
            compared = await http.post(
                "/compare",
                json={
                    "choices": [CHOICE, {**CHOICE, "model": "test_nb"}],
                    "message": PAYLOAD["message"],
                },
            )
            assert compared.json()["predictions"] == [left, middle]
            for method in expected["explanations"]:
                explanation = await http.post("/explain", json={**PAYLOAD, "method": method})
                assert explanation.json()["prediction"] == expected
                assert explanation.json()["attribution"] and MARKER not in explanation.text
            assert MARKER not in response.text + batch.text + compared.text
            telemetry = await http.get("/metrics")
            assert telemetry.status_code == 200 and MARKER not in telemetry.text

    asyncio.run(run())
    assert MARKER not in caplog.text
    assert all(
        MARKER.encode() not in p.read_bytes() for p in local_models.rglob("*") if p.is_file()
    )


def test_body_limit_cors_and_redacted_errors(
    local_models: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def stream() -> AsyncIterator[bytes]:
        yield b"{"
        yield b"x" * MAX_BODY

    async def run() -> None:
        async with client() as http:
            for body, code in [
                ({**PAYLOAD, "device": "cuda"}, 503),
                ({**PAYLOAD, "model": "missing"}, 503),
                ({**PAYLOAD, "message": {"text": " ", "language": "en"}}, 422),
                ({**PAYLOAD, "message": {"text": MARKER, "language": "es"}}, 422),
                ({**PAYLOAD, "message": {"text": MARKER + "x" * 16384, "language": "en"}}, 422),
                ({**PAYLOAD, "unexpected": MARKER}, 422),
            ]:
                response = await http.post("/predict", json=body)
                assert response.status_code == code and MARKER not in response.text
                assert set(response.json()) == {"error"}
            invalid = await http.post(
                "/predict", content="{" + MARKER, headers={"content-type": "application/json"}
            )
            assert invalid.status_code == 422 and MARKER not in invalid.text
            assert (await http.post("/batch", json={"items": []})).status_code == 422
            assert (await http.post("/batch", json={"items": [PAYLOAD] * 1001})).status_code == 422
            assert (await http.post("/predict", content=stream())).status_code == 413
            assert (await http.post("/predict", content=b"x" * (MAX_BODY + 1))).status_code == 413
            assert (
                await http.post("/predict", json=PAYLOAD, headers={"content-encoding": "gzip"})
            ).status_code == 415
            denied = await http.post(
                "/predict", json=PAYLOAD, headers={"origin": "http://unknown.invalid"}
            )
            assert denied.status_code == 403 and "access-control-allow-origin" not in denied.headers
            response = await http.options(
                "/predict", headers={"origin": ORIGINS[0], "access-control-request-method": "POST"}
            )
            assert response.headers["access-control-allow-origin"] == ORIGINS[0]

    asyncio.run(run())
    assert MARKER not in caplog.text


def test_empty_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SPAMSHIELD_STORE", str(tmp_path))

    async def run() -> None:
        async with client() as http:
            assert (await http.get("/health")).status_code == 200
            assert (await http.get("/ready")).status_code == 503
            assert (await http.post("/predict", json=PAYLOAD)).status_code == 503

    asyncio.run(run())


def test_actual_timeout_does_not_release_inference_slot() -> None:
    async def run() -> None:
        worker = Worker(0.03)
        signal = threading.Event()
        try:
            with pytest.raises(HTTPException) as expired:
                await worker.execute(lambda: signal.wait(timeout=3))
            assert expired.value.status_code == 504
            with pytest.raises(HTTPException) as busy:
                await worker.execute(lambda: 1)
            assert busy.value.status_code == 429
            signal.set()
            for _ in range(100):
                if not worker.busy:
                    break
                await asyncio.sleep(0.01)
            assert await worker.execute(lambda: 2) == 2
        finally:
            signal.set()
            worker.pool.shutdown()

    asyncio.run(run())


def test_bounded_waiting_room_orders_work_and_recovers_from_cancellation() -> None:
    async def run() -> None:
        worker = Worker(4)
        signal = threading.Event()
        order: list[int] = []
        try:
            active = asyncio.create_task(worker.execute(lambda: signal.wait(timeout=3)))
            await asyncio.sleep(0)

            def record(i: int) -> None:
                order.append(i)

            tasks = [asyncio.create_task(worker.execute(partial(record, i))) for i in range(7)]
            await asyncio.sleep(0)
            assert not order and worker.waiting == 7
            with pytest.raises(HTTPException) as busy:
                await worker.execute(lambda: record(7))
            assert busy.value.status_code == 429
            tasks[2].cancel()
            with pytest.raises(asyncio.CancelledError):
                await tasks[2]
            signal.set()
            assert await active
            for i, job in enumerate(tasks):
                if i != 2:
                    await job
            assert order == [0, 1, 3, 4, 5, 6]
            assert worker.waiting == 0 and not worker.busy
        finally:
            signal.set()
            worker.pool.shutdown()

    asyncio.run(run())
