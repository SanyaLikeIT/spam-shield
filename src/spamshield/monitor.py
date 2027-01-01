"""Run a local, read-only monitoring workspace with user-supplied server binaries."""

import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import FrameType

from .vault import PROJECT, storage, validate_store

CONFIG = PROJECT / "monitoring"


@contextmanager
def process(args: list[str], env: dict[str, str], log: Path) -> Iterator[subprocess.Popen[bytes]]:
    with log.open("ab") as output:
        child = subprocess.Popen(args, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            yield child
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


@contextmanager
def services(base: Path) -> Iterator[list[subprocess.Popen[bytes]]]:
    validate_store(base)
    prom = Path(os.environ["PROMETHEUS_HOME"]).resolve()
    grafana = Path(os.environ["GRAFANA_HOME"]).resolve()
    for port in (9090, 3000):
        with socket.socket() as test:
            test.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            test.bind(("127.0.0.1", port))
    subprocess.run(
        [str(prom / "promtool"), "check", "config", str(CONFIG / "prometheus.yml")], check=True
    )
    env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "TZ") if k in os.environ}
    settings = {
        **env,
        "GF_PATHS_DATA": str(base / "grafana"),
        "GF_PATHS_LOGS": str(base / "logs"),
        "GF_PATHS_PLUGINS": str(base / "plugins"),
        "GF_SERVER_HTTP_ADDR": "127.0.0.1",
        "GF_SERVER_HTTP_PORT": "3000",
        "GF_AUTH_ANONYMOUS_ENABLED": "true",
        "GF_AUTH_ANONYMOUS_ORG_ROLE": "Viewer",
        "GF_AUTH_DISABLE_LOGIN_FORM": "true",
        "GF_SECURITY_DISABLE_INITIAL_ADMIN_CREATION": "true",
        "GF_USERS_ALLOW_SIGN_UP": "false",
        "GF_ANALYTICS_REPORTING_ENABLED": "false",
        "GF_ANALYTICS_CHECK_FOR_UPDATES": "false",
        "GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES": "false",
        "GF_PLUGINS_PREINSTALL_DISABLED": "true",
        "SPAMSHIELD_PROMETHEUS_URL": "http://127.0.0.1:9090",
        "SPAMSHIELD_DASHBOARDS": str(CONFIG / "dashboards"),
    }
    with ExitStack() as stack:
        provision = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=base)))
        shutil.copytree(CONFIG / "provisioning", provision, dirs_exist_ok=True)
        for folder in ("alerting", "plugins"):
            (provision / folder).mkdir(exist_ok=True)
        settings["GF_PATHS_PROVISIONING"] = str(provision)
        first = stack.enter_context(
            process(
                [
                    str(prom / "prometheus"),
                    "--web.listen-address=127.0.0.1:9090",
                    "--config.file=" + str(CONFIG / "prometheus.yml"),
                    "--storage.tsdb.path=" + str(base / "prometheus"),
                    "--storage.tsdb.retention.time=7d",
                ],
                env,
                base / "prometheus.log",
            )
        )
        second = stack.enter_context(
            process(
                [str(grafana / "bin/grafana"), "server", "--homepath", str(grafana)],
                settings,
                base / "grafana.log",
            )
        )
        yield [first, second]


def stop(signum: int, frame: FrameType | None) -> None:
    raise SystemExit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with services(storage() / "monitoring") as children:
        print("Grafana: http://127.0.0.1:3000/d/spamshield/spamshield-operations", flush=True)
        while all(child.poll() is None for child in children):
            time.sleep(1)
        raise SystemExit("Service stopped. Inspect the local monitoring logs.")
