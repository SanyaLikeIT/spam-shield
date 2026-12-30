"""Run an isolated training attempt and retain the best validated weights."""

import json
import resource
from typing import Any, Literal

import torch

from .backbones import DISTIL, XLM
from .checkpoints import verified
from .engine import Plan, prepare, train
from .records import Report, Task, atomic, canonical, save
from .settings import Execution
from .tracking import log_report
from .vault import publish, storage, validate_store


def experiment(
    settings: Execution,
    task: Task,
    profile: Literal["pilot", "research"],
    epochs: int,
    attempt: Literal["control", "restart"],
    resume: bool,
    download: bool,
) -> dict[str, Any]:
    plan = Plan(
        task=task,
        profile=profile,
        epochs=epochs,
        name=XLM if task == "toxicity" else DISTIL,
        interval=2 if profile == "pilot" else 100,
    )
    job = prepare(settings, plan, download)
    base = storage()
    validate_store(base)
    folder = base / "training" / job.run.key / attempt
    print(
        json.dumps(
            {
                "attempt": attempt,
                "training": job.run.key,
                "updates_per_epoch": job.steps,
                "resume": resume,
                "device": str(job.device),
            }
        ),
        flush=True,
    )
    torch.cuda.reset_peak_memory_stats(job.device)
    cursor = train(job, folder, resume)
    if not cursor.finished or not cursor.best:
        raise RuntimeError("Training did not produce validated weights")
    best = verified(folder, cursor.best, ".safetensors")
    run = job.run.model_copy(
        update={
            "configuration": {
                **job.run.configuration,
                "actual_microbatch": cursor.microbatch,
                "gradient_checkpointing": cursor.microbatch == 1,
                "training_key": job.run.key,
            }
        }
    )
    stats = cursor.model_dump(exclude={"seconds"})
    atomic(folder / "curve.json", canonical(stats))
    publish(
        base,
        run,
        {"curve.json": (folder / "curve.json", "report"), "best.safetensors": (best, "model")},
    )
    report = Report(
        run=run,
        device=str(job.device),
        wall_seconds=cursor.seconds,
        peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_vram_mib=torch.cuda.max_memory_allocated(job.device) / 2**20,
        parameters={**run.configuration, "attempt": attempt, "resumed": resume},
        metrics={
            "updates": float(cursor.step),
            "weight_bytes": float(best.stat().st_size),
            "best_inner_ap": max(r["ap"] for r in cursor.curve),
            "epochs": float(cursor.epoch),
        },
        intervals={},
        failures=cursor.failures,
    )
    record = log_report(base, report)
    save(base / "reports" / run.key / f"{record}.json", report)
    save(folder / "run.json", run)
    return {
        "run": run.key,
        "record": record,
        "training": job.run.key,
        "best": cursor.best,
        "curve": cursor.curve,
        "seconds": cursor.seconds,
        "peak_vram_mib": report.peak_vram_mib,
        "peak_ram_mib": report.peak_ram_mib,
        "failures": cursor.failures,
    }
