"""A bounded Optuna grid with one-factor contrasts on fixed training folds."""

import fcntl
import json
import resource
import tempfile
import time
from pathlib import Path
from statistics import mean
from typing import Any, Literal, Self

import numpy as np
import optuna
from optuna.trial import TrialState
from pydantic import Field, model_validator

from .classic import N_FOLDS, Objective, compare, folds, objective
from .linear import Method, Options, View, export, fit_views, load_bundle
from .partitions import TASKS, Example, load_partition, split_key
from .records import (
    Record,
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
from .tracking import log_report
from .vault import PROJECT, Kind, publish, storage, validate_store

GRID = PROJECT / "configs/search.json"


class Recipe(Options):
    method: Method
    view: View = "union"

    @property
    def options(self) -> Options:
        return Options.model_validate(self.model_dump(exclude={"method", "view"}))

    @property
    def model(self) -> str:
        return f"{self.view}_{self.method}"


class Design(Record):
    sampler: Literal["GridSampler"]
    seed: int = Field(ge=0)
    folds: int
    minimum_completed: dict[Task, int]
    max_attempts: int
    reference: str
    recipes: dict[str, Recipe]

    @model_validator(mode="after")
    def check(self) -> Self:
        if (
            self.reference not in self.recipes
            or self.folds != N_FOLDS
            or set(self.minimum_completed) != set(TASKS)
            or set(self.minimum_completed.values()) != {len(self.recipes)}
            or self.max_attempts < len(self.recipes)
            or len(set(self.recipes.values())) != len(self.recipes)
            or any(not name.isidentifier() for name in self.recipes)
        ):
            raise ValueError("Invalid search design")
        return self


def fold_digest(rows: list[Example], seed: int) -> str:
    return fingerprint([[rows[i].uid for i in block] for block in folds(rows, seed, "grouped")])


def _entry(trial: optuna.trial.FrozenTrial) -> dict[str, Any]:
    return {
        "number": trial.number,
        "recipe": trial.params.get("recipe"),
        "state": trial.state.name,
        "duration": trial.duration.total_seconds() if trial.duration else None,
        "value": trial.value,
        "details": trial.user_attrs,
    }


def _trial(
    trial: optuna.Trial,
    design: Design,
    rows: list[Example],
    directory: Path,
    expected: str,
    metric: Objective,
) -> float:
    name = trial.suggest_categorical("recipe", list(design.recipes))
    recipe = design.recipes[name]
    try:
        stats, scores, timings = compare(
            rows, design.seed, "grouped", recipe.options, (recipe.view,), (recipe.method,)
        )
        assignment = stats["fold_ids"]
        actual = fingerprint(
            [[rows[i].uid for i, n in enumerate(assignment) if n == k] for k in range(N_FOLDS)]
        )
        if actual != expected or any(v["rows"] for v in stats["overlap"]):
            raise ValueError("Fold assignment mismatch")
        detail = stats["models"][recipe.model]
        dest = directory / f"{name}.json"
        atomic(
            dest,
            canonical(
                {
                    "scores": scores[recipe.model],
                    "fold_ids": assignment,
                    "order": fingerprint([r.uid for r in rows]),
                }
            )
            + b"\n",
        )
        trial.set_user_attr("oof", sha(dest))
        trial.set_user_attr("folds", actual)
        trial.set_user_attr("model", detail)
        trial.set_user_attr("fit_seconds", timings[recipe.model])
        trial.set_user_attr("stop", "all_folds_complete")
        trial.set_user_attr("objective", metric)
        return float(detail[f"mean_{metric}"])
    except (Exception, KeyboardInterrupt) as error:
        trial.set_user_attr("stop", type(error).__name__)
        raise


def optimize(
    directory: Path,
    design: Design,
    rows: list[Example],
    key: str,
    *,
    task: Task,
    limit: int | None = None,
) -> optuna.Study:
    """The caller holds the exclusive study lock for the entire search."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    uri = "sqlite:///" + str(directory.resolve() / "study.sqlite")
    sampler = optuna.samplers.GridSampler({"recipe": list(design.recipes)}, seed=design.seed)
    study = optuna.create_study(
        storage=uri, study_name=key, sampler=sampler, direction="maximize", load_if_exists=True
    )
    expected = fold_digest(rows, design.seed)
    metric = objective(task)
    contract = fingerprint([key, design.model_dump(), expected, task, metric])
    if study.user_attrs.get("contract") != contract:
        if study.trials or study.user_attrs:
            raise ValueError("Study contract changed")
        study.set_user_attr("contract", contract)
    # A previous process may have exited after starting its last evaluation.
    for stale in study.get_trials(states=(TrialState.RUNNING,)):
        # Record a failure without invoking the grid sampler outside optimize().
        recovery = optuna.load_study(storage=uri, study_name=key)
        recovery.tell(stale.number, state=TrialState.FAIL)
        study.set_user_attr(f"interrupted_{stale.number}", "interrupted")
    budget = 0
    while True:
        history = study.trials
        complete = {t.params["recipe"]: t for t in history if t.state == TrialState.COMPLETE}
        for name, t in complete.items():
            if (
                name not in design.recipes
                or t.user_attrs["folds"] != expected
                or t.user_attrs["objective"] != metric
                or t.value != t.user_attrs["model"][f"mean_{metric}"]
                or sha(directory / f"{name}.json") != t.user_attrs["oof"]
            ):
                raise ValueError("Incompatible trial artifact")
        remaining = sorted(set(design.recipes) - set(complete))
        if not remaining:
            study.set_user_attr("stop", "grid_complete")
            break
        if limit is not None and budget >= limit:
            study.set_user_attr("stop", "checkpoint")
            break
        if len(history) >= design.max_attempts and not any(
            t.state == TrialState.WAITING for t in history
        ):
            study.set_user_attr("stop", "attempt_limit")
            raise RuntimeError("Search budget exhausted before minimum completion")
        if len(history) >= len(design.recipes) and not any(
            t.state == TrialState.WAITING for t in history
        ):
            study.enqueue_trial({"recipe": remaining[0]})
        study.optimize(
            lambda t: _trial(t, design, rows, directory, expected, metric), n_trials=1, n_jobs=1
        )
        budget += 1
    return study


def _contrasts(details: dict[str, Any], baseline: str, metric: Objective) -> dict[str, Any]:
    estimates = {}
    for name in details:
        reference = "nb_default" if name.startswith("nb_smooth") else baseline
        left = details[name]["folds"]
        right = details[reference]["folds"]
        deltas = [a[metric] - b[metric] for a, b in zip(left, right, strict=True)]
        estimates[name] = {
            "reference": reference,
            "fold_deltas": deltas,
            "mean_delta": mean(deltas),
        }
    return estimates


def _complete(
    base: Path,
    directory: Path,
    run: Run,
    design: Design,
    study: optuna.Study,
    rows: list[Example],
    start: float,
    previous: int,
) -> dict[str, Any]:
    trials = study.trials
    details = {
        t.params["recipe"]: t.user_attrs["model"] for t in trials if t.state == TrialState.COMPLETE
    }
    if set(details) != set(design.recipes) or len(details) != design.minimum_completed[run.task]:
        raise RuntimeError("Incomplete search")
    metric = objective(run.task)
    selected = min(details, key=lambda n: (-details[n][f"mean_{metric}"], n != design.reference, n))
    recipe = design.recipes[selected]
    result = {
        "selected": selected,
        "models": details,
        "objective": metric,
        "contrasts": _contrasts(details, design.reference, metric),
        "folds": run.inputs["folds"],
        "stop": "grid_complete",
    }
    events = [_entry(t) for t in trials]
    for event in events:
        if event["state"] != "COMPLETE":
            event["details"].setdefault("stop", "interrupted")
    atomic(directory / "trials.json", canonical(events) + b"\n")
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        folder = Path(tmp)
        atomic(folder / "comparison.json", canonical(result) + b"\n")
        fit = next(
            fit_views(rows, rows[:32], recipe.options, run.seed, (recipe.view,), (recipe.method,))
        )
        model = export(fit, run.task, split_key(run.task), run.seed, recipe.options)
        path = folder / "selected.json"
        save(path, model)
        restored = load_bundle(path, sha(path), run.task, split_key(run.task))
        np.testing.assert_allclose(
            restored.score([r.text for r in rows[:32]]), fit.scores, rtol=1e-6, atol=1e-6
        )
        files: dict[str, tuple[Path, Kind]] = {
            "selected.json": (path, "model"),
            "comparison.json": (folder / "comparison.json", "report"),
            "search.json": (GRID, "configuration"),
            "oof.json": (directory / f"{selected}.json", "report"),
        }
        publish(base, run, files)
        size = path.stat().st_size
    metrics: dict[str, float | None] = {
        "model_bytes": float(size),
        "iterations": float(fit.iterations) if fit.iterations is not None else None,
        "completed": float(len(details)),
        "attempts": float(len(trials)),
        "previous": float(previous),
    }
    for t in trials:
        metrics[f"seconds.{t.number}"] = t.duration.total_seconds() if t.duration else None
    for name, stats in details.items():
        metrics[f"ap.{name}"] = stats["mean_ap"]
        metrics[f"macro_f1.{name}"] = stats["mean_macro_f1"]
        metrics[f"sd.{name}"] = stats[f"sd_{metric}"]
        metrics[f"delta.{name}"] = result["contrasts"][name]["mean_delta"]
    report = Report(
        run=run,
        device="cpu",
        wall_seconds=time.monotonic() - start,
        peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_vram_mib=None,
        parameters={
            **run.configuration,
            "trials": sha(directory / "trials.json"),
            "stop": "grid_complete",
        },
        metrics=metrics,
        intervals={},
        failures=[],
    )
    record = log_report(base, report)
    save(base / "reports" / run.key / f"{record}.json", report)
    save(base / "search" / run.task / "run.json", run)
    return {
        "task": run.task,
        "run": run.key,
        "mlflow": record,
        "completed": len(details),
        "attempts": len(trials),
        "previous": previous,
        "selected": selected,
        "grouped_ap": details[selected]["mean_ap"],
        "objective": metric,
        "grouped_macro_f1": details[selected]["mean_macro_f1"],
        "baseline": details[design.reference][f"mean_{metric}"],
        "delta": {n: round(v["mean_delta"], 6) for n, v in result["contrasts"].items()},
    }


def search(task: Task, seed: int, limit: int | None = None) -> dict[str, Any]:
    start = time.monotonic()
    base = storage()
    validate_store(base)
    design = Design.model_validate_json(GRID.read_bytes())
    if seed != design.seed or (limit is not None and limit <= 0):
        raise ValueError("Invalid search seed or trial budget")
    rows = load_partition(task, "train", "research")
    run = Run(
        task=task,
        stage="optuna",
        mode="research",
        seed=seed,
        source_code=code_hash(PROJECT),
        software=runtime_versions(),
        configuration={
            "grid": sha(GRID),
            "objective": objective(task),
            "minimum": design.minimum_completed[task],
            "sampler": design.sampler,
        },
        inputs={"folds": fold_digest(rows, seed), "order": fingerprint([r.uid for r in rows])},
        split=split_key(task),
        model_revisions={},
    )
    directory = base / "studies" / run.key
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = directory / "study.sqlite"
        previous = 0
        if db.exists():
            existing = optuna.load_study(storage="sqlite:///" + str(db), study_name=run.key)
            previous = len(existing.get_trials(states=(TrialState.COMPLETE,)))
        study = optimize(directory, design, rows, run.key, task=task, limit=limit)
        if study.user_attrs["stop"] == "checkpoint":
            return {
                "task": task,
                "run": run.key,
                "stop": "checkpoint",
                "completed": len(study.get_trials(states=(TrialState.COMPLETE,))),
            }
        return _complete(base, directory, run, design, study, rows, start, previous)


def run_search(seed: int, task: Task | None, limit: int | None) -> None:
    for name in (task,) if task else TASKS:
        print(json.dumps(search(name, seed, limit), sort_keys=True), flush=True)
