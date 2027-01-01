"""Real, short-lived, loopback-only Prometheus and Grafana integration."""

import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from spamshield.drift import WINDOW
from spamshield.monitor import process, services
from spamshield.vault import PROJECT

PROM = "http://127.0.0.1:9090/api/v1"
GRAFANA = "http://127.0.0.1:3000"
API = "http://127.0.0.1:8000"
MARKER = "synthetic_local_monitor_marker"


def normal() -> list[str]:
    rows = []
    for i in range(WINDOW):
        if i < 32:
            text = "Congratulations! You won a free weekend trip for two. Reply YES to claim your prize today."
        else:
            text = "We meet at the library near the park."
            if i >= 192:
                text += " The garden is open on Saturday. Please bring the blue folder."
            if i >= 240:
                text += " We are planning the workshop in the reading room." * 2
            if i >= 253:
                text += " The new timetable is on the board." * 5
        if i < 28:
            text += " 123456789"
        elif i < 33:
            text += " 2026"
        elif i < 68:
            text += " 10"
        rows.append(text)
    return rows


def test_live_monitoring(tmp_path: Path) -> None:
    with socket.socket() as test:
        test.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        test.bind(("127.0.0.1", 8000))
    with (
        process(
            [sys.executable, "-m", "spamshield", "api"], dict(os.environ), tmp_path / "api.log"
        ) as api,
        services(tmp_path / "services") as procs,
        httpx.Client(trust_env=False, timeout=10) as http,
    ):

        def wait(predicate: Callable[[], bool]) -> None:
            for _ in range(120):
                assert all(p.poll() is None for p in [api, *procs])
                try:
                    if predicate():
                        return
                except (httpx.ConnectError, httpx.HTTPStatusError):
                    pass
                time.sleep(0.5)
            raise AssertionError("Local monitoring deadline exceeded")

        def query(expr: str) -> list[float]:
            response = http.get(PROM + "/query", params={"query": expr}).raise_for_status()
            return [float(s["value"][1]) for s in response.json()["data"]["result"]]

        def send(rows: list[str]) -> None:
            payload = [
                {
                    "task": "sms",
                    "model": "selected",
                    "device": "cpu",
                    "message": {"text": t, "language": "en"},
                }
                for t in rows
            ]
            result = http.post(API + "/batch", json={"items": payload}, timeout=30)
            assert result.is_success and len(result.json()["predictions"]) == len(rows)

        def alarms() -> list[float]:
            return query('ALERTS{alertname="SpamShieldDrift",alertstate="firing"}')

        wait(lambda: http.get(GRAFANA + "/api/dashboards/uid/spamshield").is_success)
        wait(lambda: query('up{job="spamshield"}') == [1])
        assert http.post(API + "/predict", json={"invalid": MARKER}).status_code == 422
        shifted = [MARKER + " 1234567890 " + "green banner " * 40] * WINDOW
        send(shifted[:20])
        wait(lambda: query("spamshield_pending") == [20])
        assert query("spamshield_psi") == [] and not alarms()
        send(shifted[20:])
        wait(lambda: query("spamshield_windows_total") == [1])
        assert not alarms()
        send(shifted)
        wait(lambda: bool(alarms()))
        assert query('spamshield_js_bits{feature="length"}')[0] > 0.08
        print("Drift fired", len(alarms()), "features")
        send(normal())
        wait(lambda: query("spamshield_windows_total") == [3] and not alarms())
        assert query("sum(spamshield_drift)") == [0]
        assert query("sum(spamshield_decisions_total)") == [768]
        assert query('sum(spamshield_requests_total{status="422"})') == [1]
        assert query('sum(spamshield_model_load_seconds_count{outcome="success"})') == [1]
        assert query('sum(spamshield_request_seconds_count{route="/batch"})') == [4]
        assert MARKER not in http.get(API + "/metrics").text
        panels = http.get(GRAFANA + "/api/dashboards/uid/spamshield").json()["dashboard"]["panels"]
        assert len(panels) == 12
        for panel in panels:
            values = query(panel["targets"][0]["expr"])
            if panel["title"] == "Decision shares since startup":
                assert len(values) >= 2 and abs(sum(values) - 1) < 1e-10
        print("Drift cleared. Verified all dashboard queries")
        subprocess.run(
            ["node", "e2e/grafana.ts"], cwd=PROJECT / "frontend", check=True, timeout=100
        )
    for path in tmp_path.rglob("*.log"):
        assert MARKER.encode() not in path.read_bytes()
    assert "level=error" not in (tmp_path / "services/grafana.log").read_text()


def test_stationary_samples() -> None:
    import numpy as np

    from spamshield.drift import Reference, compare

    rng = np.random.default_rng(42)
    values = []
    for profile in Reference.load().profiles:
        for counts in profile.baseline.values():
            draws = rng.multinomial(WINDOW, np.array(counts) / sum(counts), size=1000)
            for draw in draws:
                result = compare(counts, draw.tolist())
                assert result and not result.high
                values.append(result.js)
    print("Stationary windows", len(values), "peak divergence in bits", max(values))
