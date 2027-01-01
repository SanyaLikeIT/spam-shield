"""Finite Prometheus label sets. Only the inference worker mutates drift windows."""

import time
from typing import TYPE_CHECKING

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .drift import Reference, Window, features

if TYPE_CHECKING:
    from .inference import Choice, Prediction
    from .inference import Message as Input

ROUTES = {
    "/predict",
    "/compare",
    "/batch",
    "/explain",
    "/review/import",
    "/review/action",
    "/review/save",
    "/review/saved",
    "/review",
    "/models",
    "/ready",
    "/health",
    "/review/export/scores.csv",
    "/review/export/decisions.csv",
}
LABELS = ("task", "model", "device")


class Telemetry:
    def __init__(self, ref: Reference) -> None:
        registry = self.registry = CollectorRegistry()
        self.windows = {(p.task, p.model, p.device): Window(p) for p in ref.profiles}
        self.requests = Counter(
            "spamshield_requests", "HTTP responses", ("route", "status"), registry=registry
        )
        self.latency = Histogram(
            "spamshield_request_seconds",
            "Request wall time",
            ("route",),
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120),
            registry=registry,
        )
        self.load = Histogram(
            "spamshield_model_load_seconds",
            "Model load attempts including verification",
            ("task", "device", "outcome"),
            registry=registry,
        )
        self.decisions = Counter(
            "spamshield_decisions",
            "Model decisions including comparisons",
            (*LABELS, "decision"),
            registry=registry,
        )
        self.distribution = Counter(
            "spamshield_observations",
            "Binned input and score counts",
            ("task", "feature", "bin"),
            registry=registry,
        )
        self.unmatched = Counter(
            "spamshield_unmatched",
            "Predictions without an exact drift reference",
            ("task", "device"),
            registry=registry,
        )
        self.complete = Counter(
            "spamshield_windows", "Complete drift windows", LABELS, registry=registry
        )
        self.size = Gauge(
            "spamshield_pending", "Observations in incomplete window", LABELS, registry=registry
        )
        self.last = Gauge(
            "spamshield_window_timestamp_seconds",
            "Last completed window",
            LABELS,
            registry=registry,
        )
        self.psi = Gauge(
            "spamshield_psi", "Population stability index", (*LABELS, "feature"), registry=registry
        )
        self.js = Gauge(
            "spamshield_js_bits",
            "Jensen-Shannon divergence in bits",
            (*LABELS, "feature"),
            registry=registry,
        )
        self.alert = Gauge(
            "spamshield_drift",
            "Two consecutive shifted windows",
            (*LABELS, "feature"),
            registry=registry,
        )

    def loaded(self, choice: "Choice", elapsed: float, ok: bool) -> None:
        self.load.labels(choice.task, choice.device, "success" if ok else "failure").observe(
            elapsed
        )

    def observe(self, item: "Input", prediction: "Prediction") -> None:
        p = prediction
        indices = features(item.text, item.language)
        indices["score"] = min(9, int(p.score * 10))
        for field, index in indices.items():
            self.distribution.labels(p.task, field, str(index)).inc()
        labels = (p.task, p.model, p.device)
        window = self.windows.get(labels)
        if window is None or window.profile.version != p.version:
            self.unmatched.labels(p.task, p.device).inc()
            self.decisions.labels(p.task, "other", p.device, p.decision).inc()
            return
        self.decisions.labels(*labels, p.decision).inc()
        result = window.push(indices)
        self.size.labels(*labels).set(window.n)
        if result is None:
            return
        for field, value in result.items():
            self.psi.labels(*labels, field).set(value.psi)
            self.js.labels(*labels, field).set(value.js)
            self.alert.labels(*labels, field).set(int(window.streak[field] >= 2))
        self.complete.labels(*labels).inc()
        self.last.labels(*labels).set_to_current_time()

    def render(self) -> bytes:
        return generate_latest(self.registry)


class HTTPMetrics:
    def __init__(self, app: ASGIApp, telemetry: Telemetry):
        self.app, self.telemetry = app, telemetry

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] == "/metrics":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        route = path if path in ROUTES else "other"
        start = time.perf_counter()
        status = 500

        async def record(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, record)
        finally:
            self.telemetry.requests.labels(route, str(status)).inc()
            self.telemetry.latency.labels(route).observe(time.perf_counter() - start)
