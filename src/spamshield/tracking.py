"""Log only explicit numeric metrics and opaque provenance in a local MLflow store."""

import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .local import synthetic
from .records import Report, Run, atomic, code_hash, fingerprint, runtime_versions, save, sha
from .settings import Execution
from .vault import PROJECT, publish, restore, storage, validate_store


def database(base: Path) -> str:
    validate_store(base)
    return "sqlite:///" + str(base.resolve() / "tracking.sqlite")


def client(base: Path) -> Any:
    os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    from mlflow import MlflowClient

    return MlflowClient(tracking_uri=database(base))


def log_report(base: Path, report: Report) -> str:
    tracking = client(base)
    group = "spamshield-" + report.run.mode
    current = tracking.get_experiment_by_name(group)
    experiment = (
        current.experiment_id
        if current
        else tracking.create_experiment(
            group, artifact_location=(base.resolve() / "ml-artifacts").as_uri()
        )
    )
    entry = tracking.create_run(
        experiment,
        run_name=report.run.stage,
        tags={"identity": report.run.key, "task": report.run.task, "mode": report.run.mode},
    )
    run_id = str(entry.info.run_id)
    try:
        for name, value in {
            "seed": report.run.seed,
            "source_code": report.run.source_code,
            "configuration": fingerprint(report.run.configuration),
            "split": report.run.split,
            "device": report.device,
            "versions": fingerprint(report.run.software),
            "report": fingerprint(report.model_dump(mode="json")),
        }.items():
            tracking.log_param(run_id, name, str(value))
        values = {
            **report.metrics,
            "wall_seconds": report.wall_seconds,
            "peak_ram_mib": report.peak_ram_mib,
            "peak_vram_mib": report.peak_vram_mib,
        }
        for key, number in values.items():
            if not re.fullmatch(r"[a-zA-Z0-9._/-]{1,80}", key):
                raise ValueError("Invalid metric identifier")
            if number is not None:
                tracking.log_metric(run_id, key, number)
    except Exception:
        tracking.set_terminated(run_id, status="FAILED")
        raise
    tracking.set_terminated(run_id, status="FAILED" if report.failures else "FINISHED")
    return run_id


def serve() -> None:
    base = storage()
    env = {**os.environ, "MLFLOW_ENABLE_TELEMETRY": "false", "MLFLOW_DISABLE_AGENT_HINT": "1"}
    subprocess.run(
        [
            str(Path(sys.executable).with_name("mlflow")),
            "server",
            "--host",
            "127.0.0.1",
            "--port",
            "5050",
            "--workers",
            "1",
            "--backend-store-uri",
            database(base),
            "--no-serve-artifacts",
            "--default-artifact-root",
            (base / "ml-artifacts").as_uri(),
        ],
        env=env,
        check=True,
    )


def verify_stack(settings: Execution) -> dict[str, str]:
    start = time.monotonic()
    base = storage()
    validate_store(base)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        folder = Path(tmp)
        item = folder / "sample.json"
        atomic(item, synthetic(settings))
        spec = Run(
            task="sms",
            stage="storage-check",
            mode="fixture",
            seed=settings.seed,
            source_code=code_hash(PROJECT),
            software=runtime_versions(),
            configuration={"threads": settings.threads},
            inputs={"sample": sha(item)},
            split=None,
            model_revisions={},
        )
        receipt = publish(base, spec, {"fixture/check.json": (item, "fixture")})
        if publish(base, spec, {"fixture/check.json": (item, "fixture")}) != receipt:
            raise RuntimeError("Run identity mismatch")
        restored = restore(base, spec, receipt, folder / "empty")
        if (restored / "fixture/check.json").read_bytes() != item.read_bytes():
            raise RuntimeError("DVC transfer changed bytes")
        report = Report(
            run=spec,
            device="cpu",
            wall_seconds=time.monotonic() - start,
            peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            peak_vram_mib=None,
            parameters={"files": 1},
            metrics={"restored": 1.0},
            intervals={},
            failures=[],
        )
        record = log_report(base, report)
        fetched = client(base).get_run(record)
        if fetched.info.status != "FINISHED" or fetched.data.metrics.get("restored") != 1:
            raise RuntimeError("Tracking verification failed")
        save(base / "reports" / spec.key / (record + ".json"), report)
        return {"run": spec.key, "mlflow": record, "dvc": "verified"}


if __name__ == "__main__":
    print(json.dumps(verify_stack(Execution(42, 2, 0))))
