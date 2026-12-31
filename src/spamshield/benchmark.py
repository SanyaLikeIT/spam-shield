"""One fresh worker per model and device, using identical synthetic requests."""

import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .diagnostics import driver_inventory, select_device
from .inference import Choice, Message, Runtime
from .partitions import TASKS, split_key
from .records import (
    Report,
    Run,
    Task,
    atomic,
    canonical,
    code_hash,
    fingerprint,
    runtime_versions,
    save,
)
from .registry import current
from .settings import Execution
from .tracking import log_report
from .vault import PROJECT, publish, storage

REPEATS = {1: 30, 8: 12}
WARMUPS = 3


def inputs(task: Task) -> list[Message]:
    phrases = [
        "The library opens at nine on Monday.",
        "I left the book beside the window.",
        "Please bring the green folder to our next meeting.",
        "The new timetable is on the notice board.",
        "Can we move tomorrow's practice to the afternoon?",
        "The community garden is open this weekend.",
        "The workshop is in room twelve on the second floor.",
        "We saved a seat for you at the concert.",
    ]
    if task == "email":
        phrases = [
            f"Subject: Weekly notes\n\nHello,\n{t} " + " ".join(phrases[:4]) for t in phrases
        ]
    result = [Message(text=t, language="en") for t in phrases]
    if task == "toxicity":
        result[1] = Message(language="de", text="Das Buch liegt neben dem Fenster.")
        result[2] = Message(language="es", text="Trae la carpeta verde a la próxima reunión.")
        result[4] = Message(language="de", text="Können wir morgen am Nachmittag üben?")
        result[6] = Message(language="es", text="El taller es en la sala doce.")
    return result


def summarize(seconds: list[float], size: int) -> dict[str, float]:
    if not seconds or size < 1 or not np.isfinite(seconds).all() or min(seconds) <= 0:
        raise ValueError("Invalid benchmark samples")
    p50, p95 = np.quantile(seconds, [0.5, 0.95])
    return {
        "p50_ms": float(p50 * 1000),
        "p95_ms": float(p95 * 1000),
        "rows_per_second": size * len(seconds) / sum(seconds),
    }


class VRAM:
    """Sample only this process, including allocations outside the PyTorch allocator."""

    def __init__(self) -> None:
        self.done = threading.Event()
        self.samples: list[int] = []
        self.worker = threading.Thread(target=self.sample, daemon=True)

    def sample(self) -> None:
        while not self.done.is_set():
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            for line in result.stdout.splitlines():
                pid, _, used = line.partition(",")
                if pid.strip() == str(os.getpid()) and used.strip().isdigit():
                    self.samples.append(int(used))
            self.done.wait(0.1)


def measure(selection: Choice, settings: Execution) -> dict[str, Any]:
    runtime = Runtime(settings)
    rows = inputs(selection.task)
    device = select_device(selection.device, settings.cuda_index)
    gpu = device.type == "cuda"
    sampler = VRAM()
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        sampler.worker.start()

    def elapsed(batch: list[Message]) -> float:
        if gpu:
            torch.cuda.synchronize(device)
        start = time.perf_counter_ns()
        predictions = runtime.predict(selection, batch)
        if gpu:
            torch.cuda.synchronize(device)
        seconds = (time.perf_counter_ns() - start) * 1e-9
        if any(p.model != selection.model or p.device != selection.device for p in predictions):
            raise RuntimeError("Unexpected benchmark backend")
        return seconds

    samples: dict[int, list[float]] = {}
    try:
        cold = elapsed(rows[:1])
        for batch_size, repeats in REPEATS.items():
            batches = [(rows + rows)[i : i + batch_size] for i in range(len(rows))]
            for i in range(WARMUPS):
                elapsed(batches[i])
            samples[batch_size] = [elapsed(batches[i % len(rows)]) for i in range(repeats)]
        meta = runtime.get(selection).meta
    finally:
        if gpu:
            sampler.done.set()
            sampler.worker.join()
        runtime.unload()
    if gpu and not sampler.samples:
        raise RuntimeError("GPU memory telemetry unavailable")
    return {
        "choice": selection.model_dump(),
        "version": meta.version,
        "cold_ms": cold * 1000,
        "parameters": meta.parameters,
        "weight_bytes": meta.weight_bytes,
        "warm": {str(k): summarize(v, k) for k, v in samples.items()},
        "peak_ram_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "sampled_peak_vram_mib": max(sampler.samples) if gpu else None,
        "vram_samples": len(sampler.samples),
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20
        if gpu
        else None,
    }


def experiment(task: Task, settings: Execution) -> None:
    started = time.monotonic()
    catalog, folder = current(task)
    base = storage()
    rows = inputs(task)
    measurements = []
    for model in catalog.models:
        for device in model.devices:
            choice = Choice(task=task, model=model.name, device=device)
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "spamshield.benchmark",
                    choice.model_dump_json(),
                    json.dumps(asdict(settings)),
                ],
                capture_output=True,
                text=True,
                timeout=240,
            )
            if result.returncode:
                raise RuntimeError(
                    f"Benchmark failed for {task}/{model.name}/{device}: {result.stderr[-500:]}"
                )
            record = json.loads(result.stdout)
            if record["version"] != model.version or record["choice"] != choice.model_dump():
                raise RuntimeError("Benchmark registry changed")
            measurements.append(record)
            print(
                json.dumps(
                    {
                        "task": task,
                        "model": model.name,
                        "device": device,
                        "p50_ms": record["warm"]["1"]["p50_ms"],
                    }
                ),
                flush=True,
            )
    hardware = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform.machine(),
    )
    run = Run(
        task=task,
        stage="benchmark",
        mode="research",
        seed=settings.seed,
        source_code=code_hash(PROJECT),
        inputs={
            "registry": folder.name,
            "measurements": fingerprint(measurements),
            "synthetic": fingerprint([r.model_dump() for r in rows]),
        },
        split=split_key(task),
        software=runtime_versions(),
        model_revisions={},
        configuration={
            "cpu": hardware,
            "gpu": [str(line) for line in driver_inventory()],
            "index": settings.cuda_index,
            "threads": settings.threads,
            "warmups": WARMUPS,
            "repeats": {str(k): v for k, v in REPEATS.items()},
            "cold": "catalog, verify, load and first prediction after imports and device init",
            "memory": "process RSS high water and nvidia-smi sampled every 100 ms plus query time",
            "characters": [len(m.text) for m in rows],
        },
    )
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        path = Path(tmp) / "benchmark.json"
        atomic(path, canonical(measurements))
        publish(base, run, {path.name: (path, "report")})
    metrics = {}
    for entry in measurements:
        name = entry["choice"]["model"] + "." + entry["choice"]["device"]
        metrics[name + ".cold_ms"] = entry["cold_ms"]
        for size, data in entry["warm"].items():
            for stat, value in data.items():
                metrics[f"{name}.{size}.{stat}"] = value
    report = Report(
        run=run,
        device="cpu+cuda",
        wall_seconds=time.monotonic() - started,
        peak_ram_mib=max(r["peak_ram_mib"] for r in measurements),
        peak_vram_mib=max(r["sampled_peak_vram_mib"] or 0 for r in measurements),
        parameters=run.configuration,
        metrics=metrics,
        intervals={},
        failures=[],
    )
    record_id = log_report(base, report)
    save(base / "reports" / run.key / f"{record_id}.json", report)
    save(base / "benchmark" / task / "run.json", run)
    print(
        json.dumps(
            {
                "task": task,
                "run": run.key,
                "record": record_id,
                "variants": len(measurements),
                "wall_seconds": report.wall_seconds,
            }
        ),
        flush=True,
    )


def benchmark(settings: Execution) -> None:
    for task in TASKS:
        experiment(task, settings)


if __name__ == "__main__":
    print(
        json.dumps(
            measure(Choice.model_validate_json(sys.argv[1]), Execution(**json.loads(sys.argv[2])))
        )
    )
