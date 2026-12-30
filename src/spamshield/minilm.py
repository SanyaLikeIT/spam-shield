"""Matched logistic heads on frozen MiniLM and character features."""

import json
import resource
import time
import warnings
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import Field
from sklearn.exceptions import ConvergenceWarning

from .batches import inner_split
from .diagnostics import probe, select_device
from .embeddings import WIDTH, Matrix, extract, identity, settings_for, validate
from .heldout import assess
from .linear import Options, Scores, check_classes, estimator, export, fit_views, load_bundle
from .partitions import TASKS, Example, load_partition, split_key
from .records import Digest, Record, Report, Task, atomic, canonical, fingerprint, save, sha
from .settings import Execution
from .tracking import log_report
from .vault import Kind, publish, storage, validate_store


class Head(Record):
    task: Task
    split: Digest
    features: Digest
    training: Digest
    weights: list[float] = Field(min_length=WIDTH, max_length=WIDTH)
    bias: float
    mode: Literal["english", "pooled"]

    def score(self, x: Matrix) -> Scores:
        validate(x, len(x))
        values = np.asarray(
            x @ np.asarray(self.weights, dtype=np.float64) + self.bias, dtype=np.float64
        )
        if not np.isfinite(values).all():
            raise ValueError("Invalid head output")
        return values


def fit_head(
    task: Task,
    mode: Literal["english", "pooled"],
    rows: list[Example],
    x: Matrix,
    features: str,
    seed: int,
) -> Head:
    validate(x, len(rows))
    if (
        {r.label for r in rows} != {0, 1}
        or {r.language for r in rows} != ({"en"} if mode == "english" else {"en", "es", "de"})
        or (mode == "pooled" and task != "toxicity")
    ):
        raise ValueError("Incorrect training classes or languages")
    model = estimator("logistic", Options(), seed)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, [r.label for r in rows])
    check_classes(model)
    head = Head(
        task=task,
        split=split_key(task),
        features=features,
        training=fingerprint([r.uid for r in rows]),
        mode=mode,
        weights=model.coef_[0].tolist(),
        bias=float(model.intercept_[0]),
    )
    np.testing.assert_allclose(head.score(x), model.decision_function(x), rtol=1e-6, atol=1e-6)
    return head


def load_head(path: Path, digest: str, task: Task, features: str) -> Head:
    if path.is_symlink() or sha(path) != digest:
        raise ValueError("Invalid head digest")
    head = Head.model_validate_json(path.read_bytes())
    if head.task != task or head.split != split_key(task) or head.features != features:
        raise ValueError("Incompatible MiniLM head")
    return head


def research(
    task: Task, settings: Execution, device: torch.device, download: bool
) -> dict[str, Any]:
    base = storage()
    validate_store(base)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    train = load_partition(task, "train", "research")
    dev = load_partition(task, "dev", "research")
    rows = train + dev
    spec = settings_for(task)
    run = identity(spec, rows, torch.cuda.get_device_name(device), settings.seed)
    folder = base / "embeddings" / run.key
    positions = {r.uid: i for i, r in enumerate(rows)}
    inner = inner_split(train, settings.seed, pilot=False)
    before = time.monotonic()
    matrix, cache, hit = extract(run, spec, rows, device, download)
    elapsed = time.monotonic() - before
    print(
        json.dumps(
            {
                "task": task,
                "rows": len(rows),
                "width": matrix.shape[1],
                "cache": hit,
                "extraction_seconds": elapsed,
                "batch_max_absolute_error": cache.max_difference,
            }
        ),
        flush=True,
    )
    metrics: dict[str, float | None] = {
        "feature_seconds": elapsed,
        "batch_difference": cache.max_difference,
        "batch_size": float(cache.batch_size),
        "embedding_count": float(len(rows)),
    }
    files: dict[str, tuple[Path, Kind]] = {
        "features.safetensors": (folder / "features.safetensors", "dataset"),
        "cache.json": (folder / "cache.json", "configuration"),
    }
    results: dict[str, Any] = {}
    margins: dict[str, list[float]] = {}
    modes: tuple[Literal["english", "pooled"], ...] = (
        ("english", "pooled") if task == "toxicity" else ("english",)
    )
    for mode in modes:
        transfer = task == "toxicity" and mode == "english"
        fit = [r for r in inner.train if not transfer or r.language == "en"]
        calibration = [r for r in inner.calibration if not transfer or r.language == "en"]
        evaluation = calibration + dev
        x = matrix[[positions[r.uid] for r in fit]]
        held = matrix[[positions[r.uid] for r in evaluation]]
        for family in ("minilm", "char") if task == "toxicity" else ("minilm",):
            name = f"{family}_{mode}"
            path = folder / f"{name}.json"
            start = time.monotonic()
            if family == "minilm":
                head = fit_head(task, mode, fit, x, run.key, settings.seed)
                save(path, head)
                scores = load_head(path, sha(path), task, run.key).score(held)
            else:
                options = Options()
                trained = next(
                    fit_views(fit, evaluation, options, settings.seed, ("char",), ("logistic",))
                )
                save(path, export(trained, task, split_key(task), settings.seed, options))
                bundle = load_bundle(path, sha(path), task, split_key(task))
                scores = bundle.score([r.text for r in evaluation])
                np.testing.assert_allclose(scores, trained.scores, rtol=1e-6, atol=1e-6)
            metrics[f"{name}.fit_and_score_seconds"] = time.monotonic() - start
            metrics[f"{name}.weight_bytes"] = float(path.stat().st_size)
            files[path.name] = (path, "model")
            dev_scores = scores[len(calibration) :]
            stats = assess(
                task,
                calibration,
                dev,
                scores[: len(calibration)],
                dev_scores,
                settings.seed,
                english_only=transfer,
            )
            results[name] = {
                **stats,
                "digest": sha(path),
                "training": fingerprint([r.uid for r in fit]),
                "fit_rows": len(fit),
                "calibration_rows": len(calibration),
            }
            margins[name] = dev_scores.tolist()
            for group, ap in stats["ap"].items():
                metrics[f"{name}.ap.{group}"] = ap
    for filename, content in [
        ("comparison.json", results),
        ("dev.json", {"order": fingerprint([r.uid for r in dev]), "margins": margins}),
    ]:
        atomic(folder / filename, canonical(content))
        files[filename] = (folder / filename, "report")
    publish(base, run, files)
    report = Report(
        run=run,
        device=str(device),
        wall_seconds=time.monotonic() - started,
        peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_vram_mib=torch.cuda.max_memory_allocated(device) / 2**20,
        parameters={**run.configuration, "cache_hit": hit, "threads": settings.threads},
        metrics=metrics,
        intervals={},
        failures=[] if cache.batch_size == spec.batch_size else ["cuda_oom"],
    )
    record = log_report(base, report)
    save(base / "reports" / run.key / f"{record}.json", report)
    save(base / "minilm" / task / "run.json", run)
    return {
        "task": task,
        "run": run.key,
        "record": record,
        "dev_ap": {k: v["ap"] for k, v in results.items()},
        "wall_seconds": report.wall_seconds,
        "peak_vram_mib": report.peak_vram_mib,
        "peak_ram_mib": report.peak_ram_mib,
        "failures": report.failures,
    }


def run_all(settings: Execution, download: bool) -> None:
    probe("cuda", settings)
    device = select_device("cuda", settings.cuda_index)
    for task in TASKS:
        print(json.dumps(research(task, settings, device, download)), flush=True)
        torch.cuda.empty_cache()
