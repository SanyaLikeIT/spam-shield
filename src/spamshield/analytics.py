"""Recompute development slices from the registry and export only aggregate counts."""

import json
import resource
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import ValidationError
from sklearn.metrics import average_precision_score

from .calibrated import research_files
from .calibration import Values, reliability
from .diagnostics import select_device
from .inference import Choice, Runtime
from .learning_curves import aggregate
from .partitions import TASKS, Example, load_partition, split_key
from .records import (
    Receipt,
    Report,
    Run,
    Task,
    atomic,
    canonical,
    code_hash,
    fingerprint,
    runtime_versions,
    save,
    sha,
)
from .registry import current
from .robustness import REPEATS, _statistics, interval
from .settings import Execution, configuration
from .tracking import log_report
from .vault import PROJECT, publish, restore, storage

PUBLIC = PROJECT / "frontend/public/development.json"
PIN = PROJECT / "frontend/src/development.sha256"
GRID = 101


def summarize(rows: list[Example], prob: Values, seed: int) -> dict[str, Any]:
    y = np.asarray([r.label for r in rows], dtype=float)
    if set(y) != {0, 1}:
        raise ValueError("Both classes required")
    reliability_table = reliability(y, prob)
    _, group = np.unique([r.group for r in rows], return_inverse=True)
    total = int(group.max()) + 1
    compute = _statistics(y, prob, np.where(prob >= 0.5, "flag", "pass"))
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, REPEATS, 32):
        draws = rng.integers(0, total, size=(min(32, REPEATS - start), total))
        weights = np.asarray([np.bincount(d, minlength=total) for d in draws], dtype=float)
        samples.append(compute(weights[:, group]))
    bootstrap = np.concatenate(samples)
    ap = float(average_precision_score(y, prob))
    if not np.isclose(ap, compute(np.ones((1, len(rows))))[0, 0]):
        raise ValueError("Inconsistent AP implementation")
    positive = y == 1

    def counts(mask: np.ndarray[Any, Any]) -> list[int]:
        ordered = np.sort(prob[mask])
        return [
            int(x) for x in len(ordered) - np.searchsorted(ordered, np.arange(GRID) / (GRID - 1))
        ]

    length = np.asarray([len(r.text) for r in rows])
    errors = []
    for mask in (length <= 80, (length > 80) & (length <= 320), length > 320):
        errors.append(
            {
                "n": int(mask.sum()),
                "fp": int((mask & ~positive & (prob >= 0.5)).sum()),
                "fn": int((mask & positive & (prob < 0.5)).sum()),
            }
        )
    return {
        **reliability_table,
        "groups": total,
        "positive": int(y.sum()),
        "tp": counts(positive),
        "fp": counts(~positive),
        "errors": errors,
        "ap": ap,
        "ap_interval": interval(bootstrap[:, 0]),
        "brier_interval": interval(bootstrap[:, 2]),
    }


def learning(task: Task, seed: int, work: Path) -> dict[str, Any]:
    base = storage()
    run = Run.model_validate_json((base / "active" / task / "run.json").read_bytes())
    if (run.task, run.split, run.seed, run.stage, run.mode) != (
        task,
        split_key(task),
        seed,
        "active",
        "simulation",
    ):
        raise ValueError("Unmatched active learning experiment")
    receipt = Receipt.model_validate_json((base / "index" / run.key / "receipt.json").read_bytes())
    folder = restore(base, run, receipt, work)
    details = json.loads((folder / "trials.json").read_bytes())
    summary = json.loads((folder / "curves.json").read_bytes())
    if (
        aggregate(details["trials"]) != summary["summary"]
        or summary["seeds"] != run.configuration["seeds"]
        or any(details[k] != run.inputs[k] for k in ("pool_order", "validation_order"))
    ):
        raise ValueError("Invalid active learning summary")
    return {
        "run": run.key,
        "n": details["validation_rows"],
        "groups": details["groups"],
        "seeds": summary["seeds"],
        "points": [
            {
                "strategy": s["strategy"],
                "budget": s["actual"],
                "metrics": {
                    lang: {m: {"mean": v["mean"], "sd": v["sd"]} for m, v in metrics.items()}
                    for lang, metrics in s["metrics"].items()
                },
            }
            for s in summary["summary"]
        ],
    }


def experiment(task: Task, settings: Execution, work: Path) -> dict[str, Any]:
    started = time.monotonic()
    device = select_device("cuda", settings.cuda_index)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    catalog, folder = current(task)
    dev = load_partition(task, "dev", "development")
    benchmark, _, payload = research_files(task, "benchmark", settings.seed, work / "benchmark")
    measurements = json.loads((payload / "benchmark.json").read_bytes())
    if (
        benchmark.inputs["registry"] != folder.name
        or fingerprint(measurements) != benchmark.inputs["measurements"]
    ):
        raise ValueError("Benchmark registry mismatch")
    profiles = {(m["choice"]["model"], m["choice"]["device"]): m for m in measurements}
    if set(profiles) != {(m.name, d) for m in catalog.models for d in m.devices} or len(
        profiles
    ) != len(measurements):
        raise ValueError("Missing or repeated profiles")
    active = learning(task, settings.seed, work / "learning")
    sources = json.loads((PROJECT / "configs/sources" / (task + ".json")).read_bytes())
    (source,) = [
        item
        for item in sources.values()
        if isinstance(item, dict) and item.get("purpose") == "primary"
    ]
    data = {k: source[k] for k in ("name", "revision", "sha256")}
    run = Run(
        task=task,
        stage="analytics",
        mode="development",
        seed=settings.seed,
        source_code=code_hash(PROJECT),
        software=runtime_versions(),
        inputs={
            "registry": folder.name,
            "dev_order": fingerprint([r.uid for r in dev]),
            "source": fingerprint(data),
            "benchmark": benchmark.key,
            "active": active["run"],
        },
        split=split_key(task),
        model_revisions={m.name: m.version for m in catalog.models},
        configuration={
            "bootstrap": REPEATS,
            "grid": GRID,
            "threads": settings.threads,
            "gpu": torch.cuda.get_device_name(device),
            "devices": "neural on CUDA, sparse on CPU, ONNX explicit provider comparison",
        },
    )
    runtime = Runtime(settings)
    results = []
    metrics = {}
    intervals: dict[str, tuple[float, float] | None] = {}
    for model in catalog.models:
        for backend in model.devices:
            if model.family == "transformer" and backend == "cpu":
                continue
            choice = Choice(task=task, device=backend, model=model.name)
            profile = profiles[model.name, backend]
            if profile["choice"] != choice.model_dump() or profile["version"] != model.version:
                raise ValueError("Unmatched model version")
            loaded = runtime.get(choice)
            if loaded.version != model.version:
                raise ValueError("Registry changed while scoring")
            prob = np.concatenate(
                [loaded.probability(dev[i : i + 16]) for i in range(0, len(dev), 16)]
            )
            del loaded
            runtime.unload()
            if prob.shape != (len(dev),):
                raise ValueError("Misaligned dev predictions")
            for language, policy in sorted(model.policies.items()):
                mask = np.asarray([r.language == language for r in dev])
                rows = [r for r in dev if r.language == language]
                stats = summarize(rows, prob[mask], settings.seed)
                scores = profile["warm"]["1"]
                results.append(
                    {
                        **stats,
                        "model": model.name,
                        "family": model.family,
                        "version": model.version,
                        "model_run": model.source,
                        "calibration": model.calibration.method,
                        "language": language,
                        "device": backend,
                        "low": policy.low,
                        "high": policy.high,
                        "research": backend in model.research_only,
                        "p50": scores["p50_ms"],
                        "p95": scores["p95_ms"],
                        "rss": profile["peak_ram_mib"],
                        "vram": profile["sampled_peak_vram_mib"],
                        "bytes": model.weight_bytes,
                    }
                )
                key = f"{model.name}.{backend}.{language}.ap"
                metrics[key] = stats["ap"]
                low, high = stats["ap_interval"]["ci95"]
                intervals[key] = (low, high)
            print(task, model.name, backend, len(dev), "dev records", flush=True)
    if current(task)[1] != folder:
        raise ValueError("Model registry changed")
    result = {
        "partition": "dev",
        "task": task,
        "run": run.key,
        "split": run.split,
        "registry": folder.name,
        "source": data,
        "benchmark": benchmark.key,
        "cpu": benchmark.configuration["cpu"],
        "gpu": run.configuration["gpu"],
        "repeats": benchmark.configuration["repeats"],
        "bootstrap": REPEATS,
        "seed": settings.seed,
        "active": active,
        "slices": results,
    }
    path = work / "development.json"
    atomic(path, canonical(result))
    base = storage()
    publish(base, run, {path.name: (path, "report")})
    report = Report(
        run=run,
        device="cpu+cuda",
        wall_seconds=time.monotonic() - started,
        peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_vram_mib=torch.cuda.max_memory_allocated(device) / 2**20,
        parameters=run.configuration,
        metrics=metrics,
        intervals=intervals,
        failures=[],
    )
    record = log_report(base, report)
    save(base / "reports" / run.key / (record + ".json"), report)
    save(base / run.stage / task / "run.json", run)
    print(task, run.key, len(results), "slices", report.wall_seconds, "s", flush=True)
    return result


def export(settings: Execution) -> None:
    results = []
    for task in TASKS:
        with tempfile.TemporaryDirectory(dir=storage()) as temp:
            results.append(experiment(task, settings, Path(temp)))
    if (PROJECT / "configs/freeze.json").exists():
        atomic(storage() / "replay/development.json", canonical(results) + b"\n")
        return
    atomic(PUBLIC, canonical(results) + b"\n")
    atomic(PIN, (sha(PUBLIC) + "\n").encode())


if __name__ == "__main__":
    try:
        export(configuration(PROJECT / "configs/runtime.toml"))
    except ValidationError as error:
        raise ValueError(f"Invalid research input ({error.error_count()} errors)") from None
