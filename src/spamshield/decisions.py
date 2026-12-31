"""Fit calibration on training OOF scores, then set policies only on dev."""

import json
import resource
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .calibration import Values, calibrate, choose, evaluate, reliability
from .classic import folds, objective
from .linear import load_bundle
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
)
from .settings import Execution
from .tracking import log_report
from .vault import PROJECT, Kind, publish, restore, storage, validate_store


def policies(task: Task, rows: list[Example], prob: Values, seed: int) -> dict[str, Any]:
    if len(rows) != len(prob):
        raise ValueError("Invalid dev alignment")
    result: dict[str, Any] = {}
    for language in sorted({r.language for r in rows}):
        indices = [i for i, r in enumerate(rows) if r.language == language]
        subset = [rows[i] for i in indices]
        y = np.array([r.label for r in subset], dtype=np.float64)
        p = prob[indices]
        policy = choose(task, y, p)
        sensitivity = []
        if all(len({r.group for r in subset if r.label == target}) >= 3 for target in (0, 1)):
            for held in folds(subset, seed, "grouped"):
                keep = np.ones(len(y), dtype=bool)
                keep[held] = False
                alternate = choose(task, y[keep], p[keep])
                sensitivity.append(
                    {
                        "thresholds": alternate.model_dump(),
                        "held": evaluate(alternate, y[held], p[held]),
                    }
                )
        result[language] = {
            "policy": policy.model_dump(),
            "dev": evaluate(policy, y, p),
            "reliability": reliability(y, p),
            "leave_group_fold_out": sensitivity,
        }
    return result


def chart(path: Path, task: Task, primary: dict[str, Any], comparison: dict[str, Any]) -> None:
    figure = Figure(figsize=(12, 5.2), dpi=120, layout="constrained")
    FigureCanvasAgg(figure)
    left, right = figure.subplots(1, 2)
    for ax, entry, title in [
        (left, primary, "Tuned model"),
        (right, comparison, "Character logistic regression"),
    ]:
        ax.plot([0, 1], [0, 1], color="#8793a1", linestyle="--", linewidth=1)
        for name, result in entry["methods"].items():
            color = {"raw": "#1659ac", "platt": "#15816e", "temperature": "#b34824"}[name]
            bins = [b for b in result["dev"]["bins"] if b["n"]]
            x = [b["predicted"] for b in bins]
            y = [b["observed"] for b in bins]
            ax.plot(
                x, y, label=f"{name}   ECE {result['dev']['ece']:.3f}", color=color, linewidth=1.6
            )
            ax.scatter(x, y, s=[12 + 2 * np.sqrt(b["n"]) for b in bins], color=color, alpha=0.72)
        ax.set(
            xlim=(-0.02, 1.02),
            ylim=(-0.02, 1.02),
            title=title,
            xlabel="Mean probability",
            ylabel="Observed positive fraction",
        )
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=3, fontsize=8, frameon=False
        )
        ax.grid(alpha=0.14)
    figure.suptitle(
        f"{task.upper()}   /   Dev reliability   ·   marker area increases with bin count"
    )
    figure.savefig(path)
    figure.clear()


def _load_scores(
    folder: Path, section: str, train: list[Example], seed: int
) -> tuple[dict[str, Any], dict[str, list[float]], list[int]]:
    comparison = json.loads((folder / "comparison.json").read_bytes())
    oof = json.loads((folder / "oof.json").read_bytes())
    if oof["order"] != fingerprint([r.uid for r in train]):
        raise ValueError("OOF order mismatch")
    expected = [-1] * len(train)
    for fold, indices in enumerate(folds(train, seed, "grouped")):
        for i in indices:
            expected[i] = fold
    if section == "classical":
        ids = comparison["grouped"]["fold_ids"]
        scores = oof["scores"]
    else:
        ids = oof["fold_ids"]
        scores = {"selected": oof["scores"]}
    if ids != expected or -1 in expected:
        raise ValueError("Changed OOF folds")
    return comparison, scores, expected


def research(task: Task, settings: Execution) -> dict[str, Any]:
    base = storage()
    validate_store(base)
    start = time.monotonic()
    key = split_key(task)
    train = load_partition(task, "train", "research")
    dev = load_partition(task, "dev", "research")
    y = np.asarray([r.label for r in train], dtype=np.float64)
    dev_y = np.asarray([r.label for r in dev], dtype=np.float64)
    order = fingerprint([r.uid for r in dev])
    inputs = {"dev_order": order}
    results: dict[str, Any] = {}
    margins: dict[str, list[float]] = {}
    metrics: dict[str, float | None] = {}
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        work = Path(tmp)
        for section in ("classical", "search"):
            source = Run.model_validate_json((base / section / task / "run.json").read_bytes())
            if (
                source.task != task
                or source.mode != "research"
                or source.split != key
                or source.seed != settings.seed
                or source.stage != ("optuna" if section == "search" else "classical")
                or source.configuration.get("objective", "ap") != objective(task)
                or source.inputs["order"] != fingerprint([r.uid for r in train])
            ):
                raise ValueError("Incompatible classifier source")
            receipt = Receipt.model_validate_json(
                (base / "index" / source.key / "receipt.json").read_bytes()
            )
            folder = restore(base, source, receipt, work / section)
            inputs[section] = source.key
            inputs[section + "_receipt"] = fingerprint(receipt.model_dump())
            _, scores, ids = _load_scores(folder, section, train, settings.seed)
            models = [a for a in receipt.artifacts if a.kind == "model"]
            if set(scores) != {Path(a.name).stem for a in models}:
                raise ValueError("OOF/model mismatch")
            for artifact in models:
                name = Path(artifact.name).stem
                model = load_bundle(folder / artifact.name, artifact.sha256, task, key)
                dev_x = model.score([r.text for r in dev])
                calibration, info = calibrate(
                    y,
                    np.asarray(scores[name], dtype=np.float64),
                    np.asarray(ids, dtype=np.int64),
                    "margin" if model.method == "svc" else "logit",
                    dev_y,
                    dev_x,
                )
                p = calibration.predict(dev_x)
                results[name] = {
                    "digest": artifact.sha256,
                    "calibration": info,
                    "languages": policies(task, dev, p, settings.seed),
                }
                margins[name] = dev_x.tolist()
                for metric in ("brier", "ece"):
                    metrics[f"{name}.{metric}"] = info["methods"][info["selected"]]["dev"][metric]
        plot = work / "reliability.png"
        chart(
            plot, task, results["selected"]["calibration"], results["char_logistic"]["calibration"]
        )
        spec = Run(
            task=task,
            stage="calibration",
            mode="research",
            seed=settings.seed,
            source_code=code_hash(PROJECT),
            software=runtime_versions(),
            inputs=inputs,
            configuration={
                "bins": 10,
                "minimum_precision": 0.98,
                "minimum_flags": 30,
                "combined_recall": 0.95,
                "toxicity_review_recall": 0.90,
                "selection": "crossfit_brier",
            },
            split=key,
            model_revisions={},
        )
        files: dict[str, tuple[Path, Kind]] = {plot.name: (plot, "report")}
        for filename, content in [
            ("policies.json", results),
            ("dev.json", {"order": order, "margins": margins}),
        ]:
            target = work / filename
            atomic(target, canonical(content) + b"\n")
            files[filename] = (target, "report")
        publish(base, spec, files)
    report = Report(
        run=spec,
        device="cpu",
        wall_seconds=time.monotonic() - start,
        peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_vram_mib=None,
        parameters=spec.configuration,
        metrics=metrics,
        intervals={},
        failures=[],
    )
    record = log_report(base, report)
    save(base / "reports" / spec.key / f"{record}.json", report)
    save(base / "calibration" / task / "run.json", spec)
    return {
        "task": task,
        "run": spec.key,
        "mlflow": record,
        "models": len(results),
        "brier": metrics["selected.brier"],
        "ece": metrics["selected.ece"],
        "dev": {
            lang: {"policy": detail["policy"], "metrics": detail["dev"]}
            for lang, detail in results["selected"]["languages"].items()
        },
    }


def run_all(settings: Execution) -> None:
    for task in TASKS:
        print(json.dumps(research(task, settings), sort_keys=True), flush=True)
