"""One-way entry to held-out data. Replays always get separate, explicit run identities."""

import json
import resource
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from .calibration import Values
from .diagnostics import probe, select_device
from .final_stats import Samples, Table, difference, evaluate, quality
from .freeze import LOCK, check_run, prepare, providers, read_freeze, write_once
from .inference import Choice, Loaded, Runtime
from .parity import tolerances
from .partitions import TASKS, Example, _verified, snapshot, split_key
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
from .robustness import decisions
from .settings import Execution
from .stress import evaluate_edits
from .tracking import log_report
from .vault import PROJECT, publish, restore, storage, validate_store


def _corpora(
    lock: Table, settings: Execution, repeat: bool
) -> tuple[dict[Task, dict[str, list[Example]]], Table]:
    if read_freeze(LOCK) != lock or prepare(settings, create=False, repeat=repeat) != lock:
        raise PermissionError("Unverified final evaluation")
    base = storage()
    corpora: dict[Task, dict[str, list[Example]]] = {}
    audits: Table = {}
    for task in TASKS:
        run = check_run(task, f"splits/{task}", "split", settings.seed)
        receipt = Receipt.model_validate_json(
            (base / "index" / run.key / "receipt.json").read_bytes()
        )
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            payload = restore(base, run, receipt, Path(tmp))
            spec = snapshot(payload, task, split_key(task))
            audit = json.loads((payload / "audit.json").read_bytes())
            if (
                spec.model_dump() != lock["tasks"][task]["snapshot"]
                or audit["group_overlap"] != 0
                or any(audit[p] != n for p, n in spec.sizes.items())
            ):
                raise PermissionError("Split audit mismatch")
            corpora[task] = {
                "test": _verified((payload / "test.jsonl").read_bytes(), spec, "test"),
                "external": _verified((payload / "external.jsonl").read_bytes(), spec, "external"),
            }
            audits[task] = audit
    corpora["sms"]["email_test"] = corpora["email"]["test"]
    corpora["email"]["sms_test"] = corpora["sms"]["test"]
    return corpora, audits


def score(loaded: Loaded, rows: list[Example]) -> Values:
    result = np.concatenate([loaded.probability(rows[i : i + 16]) for i in range(0, len(rows), 16)])
    if result.shape != (len(rows),) or not np.isfinite(result).all():
        raise ValueError("Invalid prediction shape")
    return result


def compare(
    task: Task, blocks: dict[str, list[Example]], runtime: Runtime, lock: Table, folder: Path
) -> Table:
    plan = lock["plan"]
    proposal = lock["tasks"][task]
    pairs = proposal["pairs"]
    results: Table = {p: {} for p in blocks}
    series: dict[str, dict[str, Samples]] = {p: {} for p in blocks}
    sources: dict[str, dict[str, Values]] = {p: {} for p in blocks}
    exports: Table = {p: {} for p in blocks}
    edits: Table = {}
    synthetic: Table = {}
    catalog, path = current(task)
    if set(blocks) != set(plan["populations"][task]):
        raise ValueError("Incomplete final populations")
    # Keep one model resident and use the exact same row order for every comparison.
    for model in sorted(catalog.models, key=lambda m: m.family == "onnx"):
        for device in providers(model):
            profile = model.name + "." + device
            loaded = runtime.get(Choice(task=task, model=model.name, device=device))
            if loaded.version != model.version or current(task)[1] != path:
                raise PermissionError("Registry changed while scoring")
            for part, rows in blocks.items():
                prob = score(loaded, rows)
                stats, draws = evaluate(
                    task, rows, prob, model.policies, plan["seed"], plan["alternative_prevalence"]
                )
                results[part][profile] = stats
                if any(profile in pair for pair in pairs):
                    series[part][profile] = draws
                if model.name in {"selected", "student", "distilled"}:
                    sources[part][model.name] = prob
                if model.precision:
                    ref = sources[part][model.method]
                    flip = decisions(rows, ref, model.policies) != decisions(
                        rows, prob, model.policies
                    )
                    original = results[part][next(b for a, b in pairs if a == profile)]["en"]
                    differences = {
                        "max_probability": float(np.abs(ref - prob).max()),
                        "decision_rate": float(flip.mean()),
                        "ap_loss": original["ap"] - stats["en"]["ap"],
                        "recall_loss": original["combined_recall"] - stats["en"]["combined_recall"],
                    }
                    limits = tolerances()[model.precision]
                    exports[part][profile] = {
                        "differences": differences,
                        "changes": int(flip.sum()),
                        "failed": [k for k, v in differences.items() if v > getattr(limits, k)],
                        "research_on_dev": device in model.research_only,
                    }
                if part == "test" and model.name in plan["stress"][task]:

                    def predict(items: list[Example], classifier: Loaded = loaded) -> Values:
                        return score(classifier, items)

                    stress = evaluate_edits(task, rows, prob, predict, model.policies, plan["seed"])
                    if "neutral" in stress:
                        synthetic[profile] = stress.pop("neutral")
                    edits[profile] = stress
                    del predict
            del loaded
            runtime.unload()
            print(task, profile, "complete", flush=True)
    paired = {
        part: {a + " minus " + b: difference(s[a], s[b]) for a, b in pairs}
        for part, s in series.items()
    }
    result = {
        "populations": results,
        "paired": paired,
        "exports": exports,
        "edits": edits,
        "synthetic": synthetic,
    }
    atomic(folder / "metrics.json", canonical(result) + b"\n")
    return result


def run_task(
    task: Task,
    blocks: dict[str, list[Example]],
    audits: Table,
    lock: Table,
    settings: Execution,
    hardware: Table,
    repeat: bool,
    attempt: str,
) -> None:
    base = storage()
    started = time.monotonic()
    device = select_device("cuda", settings.cuda_index)
    torch.cuda.reset_peak_memory_stats(device)
    catalog, folder = current(task)
    run = Run(
        task=task,
        stage="evaluation",
        mode="final",
        seed=settings.seed,
        source_code=code_hash(PROJECT),
        software=runtime_versions(),
        inputs={
            "freeze": sha(LOCK),
            "registry": folder.name,
            **{name: fingerprint([r.uid for r in rows]) for name, rows in blocks.items()},
        },
        split=split_key(task),
        model_revisions={m.name: m.version for m in catalog.models},
        configuration={
            "repeat": repeat,
            "started": attempt,
            "gpu": hardware["gpu"],
            "threads": settings.threads,
            "bootstrap": lock["plan"]["resamples"],
            "batch": 16,
        },
    )
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        work = Path(tmp)
        stats = compare(task, blocks, Runtime(settings), lock, work)
        if current(task)[1] != folder or read_freeze(LOCK) != lock:
            raise PermissionError("Evaluation inputs changed")
        atomic(work / "audit.json", canonical(audits))
        atomic(work / "environment.json", canonical(hardware))
        save(work / "registry.json", catalog)
        atomic(work / "freeze.json", LOCK.read_bytes())
        publish(base, run, {f.name: (f, "report") for f in work.iterdir()})
    test = stats["populations"]["test"]
    metrics = {}
    intervals: dict[str, tuple[float, float] | None] = {}
    for model, table in test.items():
        for lang, row in table.items():
            name = f"{model}.{lang}.ap"
            metrics[name] = row["ap"]
            low, high = row["intervals"]["ap"]["ci95"]
            intervals[name] = (low, high)
    failures = []
    try:
        quality(test, lock["plan"]["quality"][task])
    except ValueError:
        failures.append("primary_regression")
    report = Report(
        run=run,
        device="cpu+cuda",
        wall_seconds=time.monotonic() - started,
        peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_vram_mib=torch.cuda.max_memory_allocated(device) / 2**20,
        parameters=run.configuration,
        metrics=metrics,
        intervals=intervals,
        failures=failures,
    )
    record = log_report(base, report)
    save(base / "reports" / run.key / (record + ".json"), report)
    save(base / "evaluation" / task / "run.json", run)
    print(task, run.key, record, report.wall_seconds, "seconds", flush=True)
    quality(test, lock["plan"]["quality"][task])


def evaluate_all(settings: Execution, repeat: bool) -> None:
    base = storage()
    validate_store(base)
    hardware = probe("cuda", settings)
    lock = read_freeze(LOCK)
    marker = base / "evaluation" / "opened.json"
    marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    attempt = datetime.now(UTC).isoformat()
    if not repeat:
        write_once(marker, canonical({"freeze": sha(LOCK), "started": attempt}))
    else:
        write_once(
            marker.with_name("repeat-" + fingerprint(attempt) + ".json"),
            canonical({"freeze": sha(LOCK), "started": attempt, "repeat": True}),
        )
    corpora, audits = _corpora(lock, settings, repeat)
    for task in TASKS:
        run_task(task, corpora[task], audits, lock, settings, hardware, repeat, attempt)
