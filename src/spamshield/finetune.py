"""Evaluate the selected Transformer checkpoint on disjoint calibration and dev sets."""

import gc
import json
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file

from .backbones import BERT, tokenizer
from .batches import LENGTHS, encode
from .calibration import Values, binary_scores
from .checkpoints import Cursor, verified
from .classic import language_ap
from .engine import Job, Plan, classifier, predict, prepare, train
from .heldout import assess
from .partitions import load_partition
from .records import Report, atomic, canonical, save
from .settings import Execution
from .targets import freeze
from .tracking import log_report
from .vault import Kind, publish, storage, validate_store


def frozen(job: Job, weights: Path) -> Any:
    model = classifier(job, 2)
    model.load_state_dict(load_file(weights), strict=True)
    model.requires_grad_(False).eval()
    labels = ["non_toxic", "toxic"] if job.plan.task == "toxicity" else ["ham", "spam"]
    if (
        model.config.id2label != dict(enumerate(labels))
        or model.config.num_labels != 2
        or any(p.requires_grad or p.grad is not None for p in model.parameters())
    ):
        raise RuntimeError("Unexpected labels or trainable weights")
    return model


def scores_for(model: Any, job: Job, tokens: list[list[int]], size: int) -> Values:
    logits = predict(model, tokens, job.pad_id, job.device, size)
    margins = binary_scores(logits.double().numpy())
    probability = torch.softmax(logits.to(job.device), dim=1)[:, 1].cpu().numpy()
    np.testing.assert_allclose(probability, 1 / (1 + np.exp(-margins)), rtol=1e-5, atol=1e-7)
    return margins


def best_epoch(cursor: Cursor) -> int:
    if not cursor.finished or not cursor.best or not cursor.curve:
        raise ValueError("Missing selected checkpoint")
    return 1 + int(np.argmax([entry["ap"] for entry in cursor.curve]))


def evaluate_checkpoint(job: Job, cursor: Cursor, folder: Path) -> dict[str, Any]:
    started = time.monotonic()
    epoch = best_epoch(cursor)
    assert cursor.best is not None
    best = verified(folder, cursor.best, ".safetensors")
    model = frozen(job, best)
    logits = predict(model, job.valid_ids, job.pad_id, job.device, cursor.microbatch)
    per_language = language_ap(job.rows.validation, (logits[:, 1] - logits[:, 0]).double().numpy())
    expected = cursor.curve[epoch - 1]["ap"]
    if float(np.mean(list(per_language.values()))) != expected:
        raise RuntimeError("Reloaded weights failed inner validation")
    task = job.run.task
    outputs: dict[str, tuple[Path, Kind]] = {"best.safetensors": (best, "model")}
    size = 16
    targets = None
    if job.plan.name == BERT:
        target = folder / "teacher.json"
        targets = freeze(target, model, job, cursor.best, size)
        outputs["teacher.json"] = (target, "dataset")
    dev = load_partition(task, "dev", job.plan.profile)
    tok = tokenizer(job.plan.name)
    calibration = job.rows.calibration
    scores = scores_for(model, job, encode(tok, calibration + dev, LENGTHS[task]), size)
    dev_x = scores[len(calibration) :]
    stats = assess(task, calibration, dev, scores[: len(calibration)], dev_x, job.run.seed)
    for filename, content in [
        ("curve.json", {**cursor.model_dump(exclude={"seconds"}), "selected_epoch": epoch}),
        ("comparison.json", stats),
        ("dev.json", {"order": stats["dev_order"], "margins": dev_x.tolist()}),
    ]:
        atomic(folder / filename, canonical(content))
        outputs[filename] = (folder / filename, "report")
    run = job.run.model_copy(
        update={
            "stage": "teacher",
            "configuration": {
                **job.run.configuration,
                "training_key": job.run.key,
                "actual_microbatch": cursor.microbatch,
                "gradient_checkpointing": cursor.microbatch == 1,
                "inference_batch": size,
                "labels": [model.config.id2label[i] for i in range(2)],
            },
        }
    )
    elapsed = time.monotonic() - started
    publish(storage(), run, outputs)
    report = Report(
        run=run,
        device=str(job.device),
        wall_seconds=cursor.seconds + elapsed,
        peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_vram_mib=torch.cuda.max_memory_allocated(job.device) / 2**20,
        parameters=run.configuration,
        metrics={
            "updates": float(cursor.step),
            "best_epoch": float(epoch),
            "train_seconds": cursor.seconds,
            "eval_seconds": elapsed,
            "parameters": float(sum(p.numel() for p in model.parameters())),
            "weight_bytes": float(best.stat().st_size),
            "inner_ap": expected,
            **{f"dev_ap.{k}": v for k, v in stats["ap"].items()},
            **{f"loss.{i + 1}": r["loss"] for i, r in enumerate(cursor.curve)},
        },
        intervals={},
        failures=cursor.failures,
    )
    record = log_report(storage(), report)
    save(storage() / "reports" / run.key / f"{record}.json", report)
    save(folder / "run.json", run)
    save(storage() / run.stage / task / run.mode / "run.json", run)
    return {
        "run": run.key,
        "record": record,
        "training": job.run.key,
        "weights": cursor.best,
        "targets": targets,
        "training_rows": len(job.rows.train),
        "calibration_rows": len(calibration),
        "validation_rows": len(job.rows.validation),
        "curve": cursor.curve,
        "metrics": report.metrics,
        "calibration": stats["calibration"]["selected"],
        "dev": {lang: entry["dev"] for lang, entry in stats["languages"].items()},
        "peak_ram_mib": report.peak_ram_mib,
        "peak_vram_mib": report.peak_vram_mib,
        "failures": cursor.failures,
    }


def teacher(settings: Execution, resume: bool, download: bool) -> dict[str, Any]:
    plan = Plan(name=BERT, profile="research", epochs=3)
    job = prepare(settings, plan, download)
    validate_store(storage())
    folder = storage() / "training" / job.run.key / "teacher"
    print(
        json.dumps(
            {
                "stage": "teacher",
                "training": job.run.key,
                "rows": len(job.rows.train),
                "updates_per_epoch": job.steps,
                "resume": resume,
            }
        ),
        flush=True,
    )
    torch.cuda.reset_peak_memory_stats(job.device)
    cursor = train(job, folder, resume)
    gc.collect()
    torch.cuda.empty_cache()
    return evaluate_checkpoint(job, cursor, folder)
