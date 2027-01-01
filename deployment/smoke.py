"""Loopback HTTP checks for a running Compose project, using only synthetic inputs."""

import argparse
import hashlib
import json
import secrets
import subprocess
import time
from typing import Any
from urllib.request import ProxyHandler, Request, build_opener

API = "http://127.0.0.1:8000"
opener = build_opener(ProxyHandler({}))


def call(
    path: str, *, method: str = "GET", payload: object = None, headers: dict[str, str] | None = None
) -> dict[str, Any]:
    body = None
    options = dict(headers or {})
    if isinstance(payload, bytes):
        body = payload
        options["Content-Type"] = "text/csv"
    elif payload is not None:
        body = json.dumps(payload).encode()
        options["Content-Type"] = "application/json"
    req = Request(API + path, method=method, data=body, headers=options)
    with opener.open(req, timeout=140) as response:
        data: dict[str, Any] = json.loads(response.read() or "{}")
        return data


def recovery(compose: list[str], key: str) -> None:
    """Stream a backup into a disposable database and verify the new decision."""
    digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()
    script = """
        set -euo pipefail
        createdb "$1"
        trap 'dropdb "$1"' EXIT
        pg_dump -Fc -d spamshield | pg_restore --exit-on-error -d "$1"
        count=$(psql -XAt -v ON_ERROR_STOP=1 -d "$1" -c \
            "SELECT count(*) FROM spamshield.decisions WHERE deletion_digest='$2' AND action='accept'")
        test "$count" = 1
    """
    subprocess.run(
        [
            *compose,
            "exec",
            "-T",
            "postgres",
            "bash",
            "-c",
            script,
            "recovery",
            "restore_" + secrets.token_hex(8),
            digest,
        ],
        check=True,
        timeout=120,
    )


def monitoring_ready() -> None:
    with opener.open("http://127.0.0.1:3000/api/dashboards/uid/spamshield", timeout=10) as r:
        assert json.load(r)["dashboard"]["panels"]
    url = "http://127.0.0.1:9090/api/v1/query?query=spamshield_decisions_total"
    for _ in range(20):
        with opener.open(url, timeout=5) as r:
            if any(
                row["metric"]["job"] == "spamshield" and float(row["value"][1]) > 0
                for row in json.load(r)["data"]["result"]
            ):
                return
        time.sleep(1)
    raise RuntimeError("Prometheus could not scrape API decisions")


def check(profile: str, monitoring: bool) -> None:
    if profile not in ("light", "gpu"):
        raise ValueError("Select light or gpu")
    compose = ["docker", "compose", "--profile", profile]
    service = "cuda" if profile == "gpu" else "cpu"
    components = [service, "frontend", "mlflow", "postgres"]
    if monitoring:
        compose.extend(["--profile", "monitoring"])
        components.extend(["prometheus", "grafana"])
    for component in components:
        actual = subprocess.check_output([*compose, "exec", "-T", component, "id", "-u"], text=True)
        assert int(actual) > 0
    assert b"SpamShield" in opener.open("http://127.0.0.1:5173/", timeout=10).read()
    assert opener.open("http://127.0.0.1:5050/health", timeout=10).status == 200
    assert call("/ready")["status"] == "ready"
    model = "distilled" if service == "cuda" else "selected"
    item = {
        "task": "sms",
        "model": model,
        "device": service,
        "message": {"language": "en", "text": "The library opens on Thursday."},
    }
    result = call("/predict", method="POST", payload=item)["prediction"]
    assert result["device"] == service and result["model"] == model and 0 <= result["score"] <= 1
    imported = call(
        "/review/import?task=sms&model=selected&device=cpu&language=en",
        method="POST",
        payload=b"text\nThe music room is ready.\n",
    )
    session = {"X-Review-Session": imported["session"]}
    action = {"action": "accept", "row_id": imported["state"]["pending"][0]}
    call("/review/action", method="POST", payload=action, headers=session)
    key = {"X-Review-Key": secrets.token_hex(16)}
    assert (
        call("/review/save", method="POST", payload={"consent": True}, headers=session | key)[
            "saved"
        ]
        == 1
    )
    subprocess.run([*compose, "stop", service], check=True)
    subprocess.run([*compose, "restart", "postgres"], check=True)
    subprocess.run(
        [*compose, "up", "--no-build", "--wait", "--wait-timeout", "90", "postgres"], check=True
    )
    subprocess.run([*compose, "up", "--no-build", "--wait", "--wait-timeout", "150"], check=True)
    recovery(compose, key["X-Review-Key"])
    assert call("/review/saved", method="DELETE", headers=key)["deleted"] == 1
    again = call("/predict", method="POST", payload=item)["prediction"]
    assert again == result
    if monitoring:
        monitoring_ready()
    print(
        profile,
        "readiness, non-root services, inference, migrations, restart and restore passed",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=["light", "gpu"])
    parser.add_argument("--monitoring", action="store_true")
    args = parser.parse_args()
    check(args.profile, args.monitoring)
