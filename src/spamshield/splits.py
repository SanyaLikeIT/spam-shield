"""Private preparation and structural audit of all three benchmark tasks."""

import hashlib
import json
import tempfile
import time
from pathlib import Path
from typing import Literal

from .grouping import Allocation, Item, allocate, components
from .ingestion import log_ingest
from .partitions import PARTS, TASKS, Part, Snapshot, serialize, snapshot, split_key
from .records import (
    Receipt,
    Run,
    Task,
    atomic,
    canonical,
    code_hash,
    fingerprint,
    runtime_versions,
    safe_child,
    save,
    sha,
)
from .settings import Execution
from .vault import PROJECT, Kind, publish, restore, storage, validate_store

SOURCES: dict[Task, tuple[str, str]] = {
    "sms": ("uci", "india"),
    "email": ("enron", "apache"),
    "toxicity": ("textdetox", "toxicchat"),
}


def _receipt(base: Path, run: Run) -> Receipt:
    return Receipt.model_validate_json((base / "index" / run.key / "receipt.json").read_bytes())


def _inventory(base: Path, task: Task) -> tuple[list[Item], dict[str, str]]:
    spec = Run.model_validate_json((base / "sources" / task / "run.json").read_bytes())
    manifest = PROJECT / f"configs/sources/{task}.json"
    if (
        spec.task != task
        or spec.stage != f"ingest-{task}"
        or spec.mode != "research"
        or spec.configuration.get("manifest") != sha(manifest)
    ):
        raise ValueError("Incompatible source run")
    inputs: dict[str, str] = {task: sha(manifest)}
    items = []
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        folder = restore(base, spec, _receipt(base, spec), Path(tmp))
        if sha(folder / "sources.json") != inputs[task]:
            raise ValueError("Source catalogue mismatch")
        for i, name in enumerate(SOURCES[task]):
            path = folder / f"{name}.jsonl"
            inputs[name] = sha(path)
            with path.open("rb") as stream:
                for line in stream:
                    row = json.loads(line)
                    language = row.get("language", "en")
                    if (
                        language not in {"en", "es", "de"}
                        or type(row["label"]) is not int
                        or row["label"] not in (0, 1)
                        or not row["text"].strip()
                        or type(row["row"]) is not int
                    ):
                        raise ValueError("Invalid source record")
                    if task == "toxicity" and row["split"] != ("test" if i else language):
                        raise ValueError("Unexpected toxicity partition")
                    items.append(
                        Item(
                            uid=fingerprint([name, language, row["row"]]),
                            task=task,
                            language=language,
                            text=row["text"],
                            label=1 if row["label"] else 0,
                            external=bool(i),
                            official="test" if task == "toxicity" and i else None,
                            subject=row.get("subject", ""),
                            links=tuple(row.get("thread_links", [])),
                            translation=row.get("translation_family"),
                        )
                    )
    return items, inputs


def describe(task: Task, seed: int, inputs: dict[str, str], plan: Allocation) -> Snapshot:
    return Snapshot(
        task=task,
        seed=seed,
        inputs=inputs,
        files={p: hashlib.sha256(serialize(plan.parts[p])).hexdigest() for p in PARTS},
        sizes={p: len(plan.parts[p]) for p in PARTS},
        assignment=fingerprint([(p, r.uid, r.group) for p in PARTS for r in plan.parts[p]]),
    )


def _verify_files(folder: Path, spec: Snapshot, parts: tuple[Part, ...]) -> None:
    if snapshot(folder, spec.task, spec.key) != spec:
        raise ValueError("Invalid split snapshot")
    for p in parts:
        if sha(safe_child(folder, f"{p}.jsonl")) != spec.files[p]:
            raise ValueError("Partition checksum mismatch")


def _save(base: Path, spec: Snapshot, plan: Allocation, start: float) -> None:
    run = Run(
        task=spec.task,
        stage="split",
        mode="research",
        seed=spec.seed,
        source_code=code_hash(PROJECT),
        software=runtime_versions(),
        configuration={"algorithm": spec.algorithm},
        inputs=spec.inputs,
        split=spec.key,
        model_revisions={},
    )
    folder = base / "partitions" / spec.key
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        work = Path(tmp)
        save(work / "manifest.json", spec)
        atomic(work / "audit.json", canonical(plan.audit) + b"\n")
        files: dict[str, tuple[Path, Kind]] = {
            "manifest.json": (work / "manifest.json", "configuration"),
            "audit.json": (work / "audit.json", "report"),
        }
        for p in PARTS:
            path = work / f"{p}.jsonl"
            atomic(path, serialize(plan.parts[p]))
            files[path.name] = (path, "dataset")
        _verify_files(work, spec, PARTS)
        publish(base, run, files)
        if folder.exists():
            _verify_files(folder, spec, PARTS[:2])
        else:
            ready = work / "development"
            ready.mkdir(mode=0o700)
            for name in ("manifest.json", "train.jsonl", "dev.jsonl"):
                (work / name).rename(ready / name)
            folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            ready.rename(folder)
    log_ingest(base, run, start, plan.audit, category="splits")


def _verify(base: Path, spec: Snapshot, plan: Allocation) -> None:
    folder = safe_child(base, f"partitions/{spec.key}")
    _verify_files(folder, spec, PARTS[:2])
    if {p.name for p in folder.iterdir()} != {"manifest.json", "train.jsonl", "dev.jsonl"}:
        raise ValueError("Unexpected development file")
    run = Run.model_validate_json((base / "splits" / spec.task / "run.json").read_bytes())
    if (
        run.task != spec.task
        or run.split != spec.key
        or run.inputs != spec.inputs
        or run.stage != "split"
    ):
        raise ValueError("Split provenance mismatch")
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        copy = restore(base, run, _receipt(base, run), Path(tmp))
        _verify_files(copy, spec, PARTS)
        if json.loads((copy / "audit.json").read_bytes()) != plan.audit:
            raise ValueError("Split audit changed")


def audit(
    settings: Execution, action: Literal["data", "audit", "audit-splits"]
) -> dict[str, dict[str, int | str]]:
    start = time.monotonic()
    base = storage()
    validate_store(base)
    items = []
    inputs = {}
    for task in TASKS:
        rows, hashes = _inventory(base, task)
        items.extend(rows)
        inputs.update(hashes)
    groups = components(items)
    results: dict[str, dict[str, int | str]] = {}
    for task in TASKS:
        plan = allocate(task, groups, settings.seed)
        spec = describe(task, settings.seed, inputs, plan)
        if action != "audit":
            if split_key(task) != spec.key:
                raise ValueError("Recomputed split differs from the pinned manifest")
            if action == "data":
                _save(base, spec, plan, start)
            else:
                _verify(base, spec, plan)
        results[task] = {"key": spec.key, **plan.audit}
    return results
