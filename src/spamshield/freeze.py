"""Pin experiment choices and all data and model identities before scoring."""

import json
import os
import tempfile
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .backbones import snapshot as backbone
from .partitions import TASKS, snapshot, split_key
from .records import Receipt, Run, Task, canonical, fingerprint, safe_child, sha
from .registry import Model, current
from .robustness import EDITS, REPEATS
from .settings import Device, Execution
from .splits import SOURCES
from .vault import PROJECT, storage

LOCK = PROJECT / "configs/freeze.json"
PLAN = PROJECT / "configs/evaluation.json"
DEV = PROJECT / "frontend/public/development.json"


def dependencies() -> dict[str, str]:
    modules = [
        "acquire",
        "active",
        "analytics",
        "attribution",
        "backbones",
        "batches",
        "benchmark",
        "calibrated",
        "calibration",
        "checkpoints",
        "classic",
        "contrast",
        "decisions",
        "diagnostics",
        "distil",
        "distillation",
        "embeddings",
        "engine",
        "evaluation",
        "final_stats",
        "finetune",
        "freeze",
        "grouping",
        "heldout",
        "inference",
        "ingestion",
        "learning_curves",
        "lengths",
        "limits",
        "linear",
        "mail",
        "mailtext",
        "minilm",
        "multilingual",
        "neutral",
        "notebook",
        "onnx_graphs",
        "onnx_study",
        "paired",
        "parity",
        "partitions",
        "portable",
        "records",
        "registry",
        "roberta",
        "robustness",
        "search",
        "settings",
        "sms",
        "splits",
        "stress",
        "targets",
        "toxicity",
        "tracking",
        "training",
        "transformer",
        "vault",
    ]
    files = [
        "uv.lock",
        "pyproject.toml",
        "pipelines/dvc.yaml",
        "notebooks/sms.ipynb",
        *(f"src/spamshield/{m}.py" for m in modules),
        *(
            f"configs/{c}"
            for c in (
                "evaluation.json",
                "models.json",
                "onnx.json",
                "runtime.toml",
                "search.json",
                "splits.json",
            )
        ),
        *(f"configs/sources/{t}.json" for t in TASKS),
    ]
    return {f: sha(PROJECT / f) for f in files}


def protocol() -> dict[str, Any]:
    plan: dict[str, Any] = json.loads(PLAN.read_bytes())
    if (
        plan["resamples"] != REPEATS
        or REPEATS < 1000
        or plan["confidence"] != 0.95
        or plan["edits"] != list(EDITS)
        or plan["seed"] != 42
    ):
        raise ValueError("Invalid evaluation plan")
    return plan


def providers(m: Model) -> list[Device]:
    return [d for d in m.devices if m.family != "transformer" or d == "cuda"]


def expected(task: Task) -> set[str]:
    views = ("char",) if task == "toxicity" else ("char", "word", "union")
    names = {f"{v}_{m}.cpu" for v in views for m in ("svc", "nb", "logistic", "dummy")}
    names.update(("selected.cpu", "minilm_english.cuda"))
    if task == "toxicity":
        names.update(
            (
                "char_english.cpu",
                "char_pooled.cpu",
                "minilm_pooled.cuda",
                "xlm_english.cuda",
                "xlm_pooled.cuda",
            )
        )
    else:
        names.add("student.cuda")
    if task == "sms":
        names.update(("teacher.cuda", "distilled.cuda", "roberta.cuda", "onnx_selected_linear.cpu"))
        names.update(
            f"onnx_{m}_{p}"
            for m in ("student", "distilled")
            for p in ("fp32.cpu", "fp32.cuda", "int8.cpu", "fp16.cuda")
        )
    return names


def check_run(task: Task, location: str, stage: str, seed: int) -> Run:
    base = storage()
    run = Run.model_validate_json(safe_child(base, location + "/run.json").read_bytes())
    index = safe_child(base, "index/" + run.key)
    receipt = Receipt.model_validate_json(safe_child(index, "receipt.json").read_bytes())
    if (
        run.task != task
        or run.stage != stage
        or run.split != split_key(task)
        or run.seed != seed
        or run != Run.model_validate_json(safe_child(index, "run.json").read_bytes())
        or receipt.key != run.key
        or not run.software
        or receipt != Receipt.model_validate_json(safe_child(index, "expected.json").read_bytes())
    ):
        raise ValueError(f"Incomplete or inconsistent study {location}")
    return run


def inventory(task: Task, settings: Execution, dev: dict[str, Any]) -> dict[str, Any]:
    catalog, folder = current(task)
    split = split_key(task)
    spec = snapshot(storage() / "partitions" / split, task, split)
    plan = protocol()
    sources = PROJECT / f"configs/sources/{task}.json"
    manifest = json.loads(sources.read_bytes())
    if (
        spec.inputs[task] != sha(sources)
        or spec.seed != settings.seed
        or settings.seed != plan["seed"]
    ):
        raise ValueError("Unmatched data version")
    for name, purpose in zip(SOURCES[task], ("primary", "external"), strict=True):
        if (
            manifest[name]["purpose"] != purpose
            or not spec.inputs[name]
            or not manifest[name]["revision"]
            or not manifest[name]["license"]
            or not manifest[name]["sha256"]
        ):
            raise ValueError("Missing source or lineage")
    stages = {
        "splits": "split",
        "inference": "registry",
        "search": "optuna",
        **{
            s: s
            for s in (
                "classical",
                "calibration",
                "minilm",
                "active",
                "lengths",
                "analytics",
                "benchmark",
                "stress",
            )
        },
    }
    paths = {f"{k}/{task}": v for k, v in stages.items()}
    if task == "sms":
        paths.update(
            {
                "sms_notebook/local": "sms_notebook",
                "encoder_comparison/sms": "encoder_comparison",
                "distillation_comparison/sms/research": "distillation_comparison",
            }
        )
    if task == "toxicity":
        paths["multilingual"] = "multilingual"
    for m in catalog.models:
        if m.family == "transformer":
            paths[f"{m.name}/{task}/research"] = m.name
        if m.family == "onnx":
            paths[f"onnx/sms/{m.method}"] = "onnx"
    studies = {k: check_run(task, k, v, settings.seed) for k, v in paths.items()}
    keys = {k: r.key for k, r in studies.items()}
    if (
        dev["registry"] != folder.name
        or dev["partition"] != "dev"
        or dev["split"] != split
        or keys[f"analytics/{task}"] != dev["run"]
        or dev["benchmark"] != keys[f"benchmark/{task}"]
        or dev["active"]["run"] != keys[f"active/{task}"]
        or dev["seed"] != settings.seed
        or studies[f"calibration/{task}"].inputs["search"] != keys[f"search/{task}"]
        or studies[f"splits/{task}"].inputs != spec.inputs
    ):
        raise ValueError("Development comparison missing or stale")
    slices = {(s["model"], s["device"], s["language"]): s for s in dev["slices"]}
    profiles = {m.name + "." + d for m in catalog.models for d in providers(m)}
    pairs = [list(pair) for pair in plan["pairs"][task]]
    models = {}
    seen = set()
    for m in catalog.models:
        if m.source not in keys.values() or studies[f"inference/{task}"].inputs[m.name] != m.source:
            raise ValueError("Unmatched model provenance")
        if m.backbone and m.backbone not in seen:
            if backbone(m.backbone).name != m.revision:
                raise ValueError("Unexpected model revision")
            seen.add(m.backbone)
        for file in m.files:
            file.verify(folder)
        for d in providers(m):
            if m.family == "onnx":
                parent = next(x for x in catalog.models if x.name == m.method)
                if parent.calibration != m.calibration or parent.policies != m.policies:
                    raise ValueError("ONNX policy changed")
                pairs.append([m.name + "." + d, parent.name + "." + providers(parent)[0]])
            for lang, p in m.policies.items():
                s = slices.pop((m.name, d, lang))
                if (
                    s["version"] != m.version
                    or s["model_run"] != m.source
                    or s["low"] != p.low
                    or s["high"] != p.high
                    or s["calibration"] != m.calibration.method
                    or not s["n"]
                ):
                    raise ValueError("Unmatched development policy")
        models[m.name] = {
            **m.model_dump(mode="json", exclude={"files", "weights", "backbone_bytes"}),
            "weight_sha256": next(f.sha256 for f in m.files if f.name == m.weights),
            "version": m.version,
            "providers": providers(m),
        }
    rule = plan["quality"][task]
    if (
        profiles != expected(task)
        or slices
        or not all(a in profiles and b in profiles for a, b in pairs)
        or [rule["candidate"], rule["baseline"]] not in pairs
        or set(plan["stress"][task]) - set(models)
    ):
        raise ValueError("Incomplete planned comparisons")
    return {
        "studies": keys,
        "models": models,
        "pairs": pairs,
        "snapshot": spec.model_dump(),
        "split": split,
    }


def write_once(path: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.fchmod(tmp.fileno(), 0o444)
        os.link(tmp.name, path)


def verified_dependencies(original: dict[str, str]) -> bool:
    current = dependencies()
    if current == original:
        return True
    # The release reader has a Ruff-formatted file list. No scorer, model or
    # decision setting is eligible for this source revision.
    reader = "src/spamshield/freeze.py"
    revision = json.loads((PROJECT / "configs/reader.json").read_bytes())
    return original.get(reader) == revision["initial"] and current == {
        **original,
        reader: revision["release"],
    }


def legacy_digest(path: Path, digest: str, task: Task) -> str:
    """Reconstruct the original JSON only when the added option has its old default."""
    import hashlib

    from .linear import load_bundle

    bundle = load_bundle(path, digest, task, split_key(task))
    if bundle.options.masked:
        raise PermissionError("Changed preprocessing")
    data = bundle.model_dump(mode="json")
    if path.read_bytes() != canonical(data) + b"\n":
        raise PermissionError("Noncanonical linear artifact")
    del data["options"]["masked"]
    return hashlib.sha256(canonical(data) + b"\n").hexdigest()


def replay_inventory(task: Task, frozen: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    if task == "toxicity":
        return new
    models = new["models"].copy()
    catalog, folder = current(task)
    for m in catalog.models:
        if m.family != "linear" or not m.weights.startswith("classical/"):
            continue
        model = models[m.name]
        digest = model["weight_sha256"]
        if digest != frozen["models"][m.name]["weight_sha256"]:
            original = legacy_digest(safe_child(folder, m.weights), digest, task)
            models[m.name] = {**model, "weight_sha256": original}
    return {**new, "models": models}


def read_freeze(path: Path) -> dict[str, Any]:
    pin = path.with_suffix(".sha256")
    if (
        path.is_symlink()
        or pin.is_symlink()
        or not pin.is_file()
        or not path.is_file()
        or sha(path) != pin.read_text().strip()
    ):
        raise PermissionError("Missing or corrupt freeze")
    lock: dict[str, Any] = json.loads(path.read_bytes())
    if (
        not verified_dependencies(lock["dependencies"])
        or lock["plan"] != protocol()
        or set(lock["tasks"]) != set(TASKS)
        or datetime.fromisoformat(lock["created"]) > datetime.now(UTC)
    ):
        raise PermissionError("Frozen experiment inputs changed")
    return lock


def prepare(settings: Execution, *, create: bool, repeat: bool = False) -> dict[str, Any]:
    if create and (repeat or LOCK.exists() or LOCK.with_suffix(".sha256").exists()):
        raise FileExistsError("Freeze cannot be replaced")
    lock = {} if create else read_freeze(LOCK)
    dev_path = (
        storage() / "replay" / "development.json"
        if repeat and (storage() / "replay" / "development.json").exists()
        else DEV
    )
    if (
        dev_path == DEV
        and sha(DEV) != (PROJECT / "frontend/src/development.sha256").read_text().strip()
    ):
        raise ValueError("Development digest mismatch")
    dev = {s["task"]: s for s in json.loads(dev_path.read_bytes())}
    tasks = {t: inventory(t, settings, dev[t]) for t in TASKS}
    if create:
        lock = {
            "created": datetime.now(UTC).isoformat(),
            "dependencies": dependencies(),
            "plan": protocol(),
            "settings": asdict(settings),
            "tasks": tasks,
            "development": sha(DEV),
        }
        write_once(LOCK, canonical(lock) + b"\n")
        write_once(LOCK.with_suffix(".sha256"), (sha(LOCK) + "\n").encode())
        return read_freeze(LOCK)
    if lock["settings"] != asdict(settings) or sha(DEV) != lock["development"]:
        raise PermissionError("Execution settings changed")
    for t, overview in tasks.items():
        if repeat:
            overview = replay_inventory(t, lock["tasks"][t], overview)
        check_frozen(lock["tasks"][t], overview, repeat)
    return lock


def check_frozen(reference: dict[str, Any], actual: dict[str, Any], repeat: bool) -> None:
    # Study IDs incorporate the entire checkout, including unrelated command handlers.
    def decisions(record: dict[str, Any]) -> str:
        items = {}
        for name, m in record["models"].items():
            # A MiniLM head also embeds its generating run key. ONNX graphs carry export metadata.
            exclude = {"source", "version"}
            if m["family"] in {"minilm", "onnx"}:
                exclude.add("weight_sha256")
            items[name] = {k: v for k, v in m.items() if k not in exclude}
        return fingerprint({**record, "models": items, "studies": sorted(record["studies"])})

    if (not repeat and reference != actual) or decisions(reference) != decisions(actual):
        raise PermissionError("Data, models, cutoffs or comparisons differ from freeze")
