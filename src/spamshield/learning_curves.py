"""Aggregate simulation rounds for local replay and chart their seed variation."""

import json
import resource
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .active import BUDGETS, LIMIT, METHODS, SEEDS, WIDTH, experiment
from .batches import inner_split
from .partitions import TASKS, load_partition, split_key
from .records import Report, Run, Task, atomic, canonical, code_hash, runtime_versions, save
from .settings import Execution
from .tracking import log_report
from .vault import PROJECT, publish, storage, validate_store


def aggregate(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary = []
    for strategy in METHODS:
        selected = sorted((t for t in trials if t["strategy"] == strategy), key=lambda t: t["seed"])
        if [t["seed"] for t in selected] != list(SEEDS):
            raise ValueError("Incomplete set of seeds")
        for steps in zip(*(t["rounds"] for t in selected), strict=True):
            actual = steps[0]["actual"]
            if any(
                step["actual"] != actual or step["requested"] != steps[0]["requested"]
                for step in steps
            ):
                raise ValueError("Unmatched budget")
            metrics: dict[str, dict[str, dict[str, Any]]] = {}
            for group in steps[0]["metrics"]:
                metrics[group] = {}
                for name in ("ap", "recall"):
                    values = [s["metrics"][group][name] for s in steps]
                    metrics[group][name] = {
                        "mean": float(np.mean(values)),
                        "sd": float(np.std(values, ddof=1)),
                        "values": values,
                    }
            summary.append(
                {
                    "strategy": strategy,
                    "requested": steps[0]["requested"],
                    "actual": actual,
                    "metrics": metrics,
                }
            )
    return summary


def chart(path: Path, task: Task, summary: list[dict[str, Any]]) -> None:
    figure = Figure(figsize=(10.5, 4.6), dpi=140, layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    for ax, metric, title in zip(
        axes, ("ap", "recall"), ("Average precision", "Recall at 0.5"), strict=True
    ):
        for method, color in (("random", "#52637d"), ("entropy", "#00786e")):
            points = [p for p in summary if p["strategy"] == method]
            x = [p["actual"] for p in points]
            y = np.asarray([p["metrics"]["macro"][metric]["mean"] for p in points])
            spread = np.asarray([p["metrics"]["macro"][metric]["sd"] for p in points])
            ax.fill_between(
                x, np.maximum(0, y - spread), np.minimum(1, y + spread), color=color, alpha=0.13
            )
            ax.plot(x, y, marker="o", linewidth=2, markersize=4, color=color, label=method.title())
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, labels=list(map(str, x)))
        ax.set(xlabel="Templates labeled", ylim=(-0.02, 1.02), title=title)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.legend(loc="lower right", frameon=False)
    figure.suptitle(
        f"{task.upper()}  /  Inner validation   ·   Language mean ± 1 SD across three seeds"
    )
    figure.savefig(path)
    figure.clear()


def simulate_task(task: Task, settings: Execution) -> dict[str, Any]:
    base = storage()
    validate_store(base)
    started = time.monotonic()
    data = inner_split(load_partition(task, "train", "simulation"), settings.seed, pilot=False)
    result = experiment(data.train, data.validation)
    summary = aggregate(result["trials"])
    run = Run(
        task=task,
        stage="active",
        mode="simulation",
        seed=settings.seed,
        source_code=code_hash(PROJECT),
        software=runtime_versions(),
        inputs={"pool_order": result["pool_order"], "validation_order": result["validation_order"]},
        split=split_key(task),
        model_revisions={},
        configuration={
            "budgets": list(BUDGETS),
            "seeds": list(SEEDS),
            "methods": list(METHODS),
            "representative": "minimum_uid",
            "model": "balanced L2 logistic",
            "C": 1.0,
            "features": "char_wb 3-5",
            "width": WIDTH,
            "limit": LIMIT,
            "threshold": 0.5,
            "threads": settings.threads,
        },
    )
    with tempfile.TemporaryDirectory(dir=base) as temp:
        path = Path(temp)
        atomic(path / "trials.json", canonical(result))
        atomic(path / "curves.json", canonical({"seeds": SEEDS, "summary": summary}))
        chart(path / "curves.png", task, summary)
        publish(
            base,
            run,
            {
                name: (path / name, "report")
                for name in ("trials.json", "curves.json", "curves.png")
            },
        )
    metrics = {
        f"{p['strategy']}.{p['actual']}.{key}.{stat}": p["metrics"]["macro"][key][stat]
        for p in summary
        for key in ("ap", "recall")
        for stat in ("mean", "sd")
    }
    rounds = [s for t in result["trials"] for s in t["rounds"]]
    metrics.update(
        fits=float(len(rounds)),
        weight_bytes=float(rounds[0]["weight_bytes"]),
        solver_iterations=float(sum(s["iterations"] for s in rounds)),
    )
    report = Report(
        run=run,
        device="cpu",
        wall_seconds=time.monotonic() - started,
        peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_vram_mib=None,
        parameters=run.configuration,
        metrics=metrics,
        intervals={},
        failures=[],
    )
    record = log_report(base, report)
    save(base / "reports" / run.key / f"{record}.json", report)
    save(base / run.stage / task / "run.json", run)
    return {
        "task": task,
        "run": run.key,
        "record": record,
        "groups": result["groups"],
        "validation": result["validation_rows"],
        "wall_seconds": report.wall_seconds,
        "rounds": len(rounds),
        "final": {k: v for k, v in metrics.items() if f".{BUDGETS[-1]}." in k},
    }


def active_learning(settings: Execution) -> None:
    for task in TASKS:
        print(json.dumps(simulate_task(task, settings)), flush=True)
