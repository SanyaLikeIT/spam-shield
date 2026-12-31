"""Nested train-only comparisons and reusable out-of-fold margins."""

import json
import resource
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Literal

import numpy as np
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold

from .grouping import grouped_folds
from .linear import METHODS, VIEWS, Method, Options, Scores, View, export, fit_views, load_bundle
from .partitions import TASKS, Example, load_partition, split_key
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
    sha,
)
from .settings import Execution
from .tracking import log_report
from .vault import PROJECT, Kind, publish, storage, validate_store

N_FOLDS = 3
Scheme = Literal["grouped", "random"]
Objective = Literal["ap", "macro_f1"]


def objective(task: Task) -> Objective:
    return "macro_f1" if task == "toxicity" else "ap"


def macro_f1(y: list[int], scores: Scores) -> float:
    # Preserve the native binary prediction, including class zero on tied margins.
    return float(f1_score(y, scores > 0, labels=[0, 1], average="macro", zero_division=0))


def fold_quality(rows: list[Example], scores: Scores) -> dict[str, Any]:
    by_lang = language_ap(rows, scores)
    labels: list[int] = [r.label for r in rows]
    f1 = {}
    for language in by_lang:
        subset = [i for i, row in enumerate(rows) if row.language == language]
        f1[language] = macro_f1([labels[i] for i in subset], scores[subset])
    return {
        "ap": mean(by_lang.values()),
        "by_language": by_lang,
        "pooled_ap": float(average_precision_score(labels, scores)),
        "macro_f1": mean(f1.values()),
        "macro_f1_by_language": f1,
        "pooled_macro_f1": macro_f1(labels, scores),
    }


def folds(rows: list[Example], seed: int, scheme: Scheme) -> list[list[int]]:
    if scheme == "grouped":
        return grouped_folds(rows, seed, N_FOLDS)
    strata = [f"{r.language}_{r.label}" for r in rows]
    split = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    return [idx.tolist() for _, idx in split.split(np.zeros(len(rows)), strata)]


def language_ap(rows: list[Example], scores: Scores) -> dict[str, float]:
    if len(rows) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid aligned scores")
    result: dict[str, float] = {}
    for lang in sorted({r.language for r in rows}):
        indices = [i for i, r in enumerate(rows) if r.language == lang]
        y = [rows[i].label for i in indices]
        if set(y) != {0, 1}:
            raise ValueError("Both classes required for AP")
        result[lang] = float(average_precision_score(y, scores[indices]))
    return result


def compare(
    rows: list[Example],
    seed: int,
    scheme: Scheme,
    options: Options,
    views: tuple[View, ...],
    methods: tuple[Method, ...] = METHODS,
) -> tuple[dict[str, Any], dict[str, list[float]], dict[str, float]]:
    splits = folds(rows, seed, scheme)
    if sorted(i for fold in splits for i in fold) != list(range(len(rows))):
        raise ValueError("Invalid cross-validation assignment")
    oof: dict[str, list[float]] = {}
    runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    durations: dict[str, float] = defaultdict(float)
    fold_ids = [-1] * len(rows)
    overlap = []
    for number, held in enumerate(splits):
        excluded = set(held)
        train = [row for i, row in enumerate(rows) if i not in excluded]
        valid = [rows[i] for i in held]
        for i in held:
            fold_ids[i] = number
        seen = {r.group for r in train}
        shared = seen & {r.group for r in valid}
        if scheme == "grouped" and shared:
            raise ValueError("Group leakage in CV")
        overlap.append(
            {
                "groups": len(shared),
                "rows": sum(r.group in shared for r in valid),
                "held": len(held),
            }
        )
        for fit in fit_views(train, valid, options, seed, views, methods):
            scores = oof.setdefault(fit.name, [float("nan")] * len(rows))
            for i, score in zip(held, fit.scores, strict=True):
                scores[i] = float(score)
            runs[fit.name].append(
                {
                    **fold_quality(valid, fit.scores),
                    "columns": fit.width,
                    "iterations": fit.iterations,
                }
            )
            durations[fit.name] += fit.fit_seconds
    if not all(np.isfinite(scores).all() for scores in oof.values()):
        raise ValueError("Incomplete OOF scores")
    models = {}
    for name, details in runs.items():
        summary: dict[str, Any] = {"folds": details}
        for metric in ("ap", "macro_f1", "pooled_ap", "pooled_macro_f1"):
            values = [float(f[metric]) for f in details]
            summary[f"mean_{metric}"] = mean(values)
            summary[f"sd_{metric}"] = pstdev(values)
        models[name] = summary
    return {"models": models, "overlap": overlap, "fold_ids": fold_ids}, oof, dict(durations)


def winner(grouped: dict[str, Any], task: Task) -> str:
    models: dict[str, Any] = grouped["models"]
    return min(models, key=lambda k: (-models[k][f"mean_{objective(task)}"], k))


def research(task: Task, settings: Execution) -> dict[str, Any]:
    start = time.monotonic()
    base = storage()
    validate_store(base)
    rows = load_partition(task, "train", "research")
    key = split_key(task)
    options = Options()
    metric = objective(task)
    views: tuple[View, ...] = ("char",) if task == "toxicity" else VIEWS
    order = fingerprint([r.uid for r in rows])
    run = Run(
        task=task,
        stage="classical",
        mode="research",
        seed=settings.seed,
        source_code=code_hash(PROJECT),
        software=runtime_versions(),
        configuration={
            "options": options.model_dump(),
            "objective": metric,
            "folds": N_FOLDS,
            "views": list(views),
            "methods": list(METHODS),
            "threads": settings.threads,
        },
        inputs={"order": order},
        split=key,
        model_revisions={},
    )
    metrics: dict[str, float | None] = {}
    results: dict[str, Any] = {
        "rows": len(rows),
        "truncated": sum(len(r.text) > options.max_chars for r in rows),
    }
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        folder = Path(tmp)
        files: dict[str, tuple[Path, Kind]] = {}
        schemes: tuple[Scheme, ...] = ("grouped", "random")
        for scheme in schemes:
            stats, scores, timings = compare(rows, settings.seed, scheme, options, views)
            results[scheme] = stats
            for name, detail in stats["models"].items():
                metrics[f"{scheme}.{name}.ap"] = detail["mean_ap"]
                metrics[f"{scheme}.{name}.macro_f1"] = detail["mean_macro_f1"]
                metrics[f"{scheme}.{name}.sd"] = detail[f"sd_{metric}"]
                metrics[f"{scheme}.{name}.fit_seconds"] = timings[name]
            metrics[f"{scheme}.overlap_rows"] = float(sum(o["rows"] for o in stats["overlap"]))
            if scheme == "grouped":
                path = folder / "oof.json"
                atomic(path, canonical({"order": order, "scores": scores}) + b"\n")
                files[path.name] = (path, "report")
        results["objective"] = metric
        selected = winner(results["grouped"], task)
        results["selected"] = selected
        results["refits"] = {}
        probe = rows[:64]
        for fit in fit_views(rows, probe, options, settings.seed, views):
            model = export(fit, task, key, settings.seed, options)
            target = folder / f"{fit.name}.json"
            save(target, model)
            restored = load_bundle(target, sha(target), task, key)
            texts = [r.text for r in probe]
            np.testing.assert_allclose(restored.score(texts), fit.scores, rtol=1e-6, atol=1e-6)
            if not np.array_equal(fit.pipeline.predict(texts), (fit.scores > 0).astype(int)):
                raise ValueError("Reconstructed class decisions differ")
            files[target.name] = (target, "model")
            results["refits"][fit.name] = {
                "iterations": fit.iterations,
                "width": fit.width,
                "bytes": target.stat().st_size,
            }
            metrics[f"refit.{fit.name}.fit_seconds"] = fit.fit_seconds
            metrics[f"refit.{fit.name}.bytes"] = float(target.stat().st_size)
            metrics[f"refit.{fit.name}.iterations"] = (
                float(fit.iterations) if fit.iterations is not None else None
            )
        atomic(folder / "comparison.json", canonical(results) + b"\n")
        files["comparison.json"] = (folder / "comparison.json", "report")
        publish(base, run, files)
    report = Report(
        run=run,
        device="cpu",
        wall_seconds=time.monotonic() - start,
        peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_vram_mib=None,
        parameters=run.configuration,
        metrics=metrics,
        intervals={},
        failures=[],
    )
    record = log_report(base, report)
    save(base / "reports" / run.key / f"{record}.json", report)
    save(base / "classical" / task / "run.json", run)
    return {
        "task": task,
        "run": run.key,
        "mlflow": record,
        "selected": selected,
        "objective": metric,
        "grouped": results["grouped"]["models"][selected][f"mean_{metric}"],
        "sd": results["grouped"]["models"][selected][f"sd_{metric}"],
        "random": results["random"]["models"][selected][f"mean_{metric}"],
        "random_overlap": metrics["random.overlap_rows"],
        "truncated": results["truncated"],
        "wall_seconds": report.wall_seconds,
        "rss_mib": report.peak_ram_mib,
    }


def run_all(settings: Execution) -> None:
    for task in TASKS:
        print(json.dumps(research(task, settings), sort_keys=True), flush=True)
