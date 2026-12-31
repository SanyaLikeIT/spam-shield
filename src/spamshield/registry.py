"""Versioned model descriptions and a local, data-only inference directory."""

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
from pydantic import Field, model_validator
from safetensors import safe_open

from .backbones import snapshot, specification
from .calibrated import research_files
from .calibration import Calibration, Policy
from .classic import objective
from .embeddings import settings_for
from .linear import load_bundle
from .minilm import load_head
from .onnx_study import SOURCES
from .partitions import TASKS, split_key
from .portable import Manifest, Precision
from .records import (
    Artifact,
    Digest,
    Receipt,
    Record,
    Run,
    Task,
    code_hash,
    fingerprint,
    runtime_versions,
    safe_child,
    save,
    sha,
)
from .settings import Device, Execution
from .transformer import MULTILINGUAL, NAMES, compatible, languages
from .vault import PROJECT, publish, restore, storage, validate_store

Family = Literal["linear", "transformer", "minilm", "onnx"]


class Model(Record):
    name: str = Field(pattern=r"^[a-z0-9_]+$")
    task: Task
    family: Family
    source: Digest
    split: Digest
    devices: list[Device]
    research_only: list[Device]
    calibration: Calibration
    policies: dict[str, Policy]
    weights: str
    files: list[Artifact]
    parameters: int = Field(gt=0)
    limit: int = Field(gt=0)
    backbone: str | None = None
    revision: str | None = None
    precision: Precision | None = None
    backbone_bytes: int = Field(default=0, ge=0)
    method: str

    @model_validator(mode="after")
    def check(self) -> Self:
        if (
            not self.devices
            or len(set(self.devices)) != len(self.devices)
            or not set(self.research_only) <= set(self.devices)
            or set(self.policies) != set(languages(self.task))
            or any(p.task != self.task for p in self.policies.values())
            or (self.family == "onnx") != (self.precision is not None)
            or (self.family in ("minilm", "transformer")) != (self.backbone is not None)
            or (self.family == "minilm" and self.devices != ["cuda"])
            or (self.family == "linear" and self.devices != ["cpu"])
            or len({a.name for a in self.files}) != len(self.files)
            or self.weights not in {a.name for a in self.files}
        ):
            raise ValueError("Invalid model configuration")
        return self

    @property
    def version(self) -> str:
        return fingerprint(self.model_dump(mode="json"))

    @property
    def weight_bytes(self) -> int:
        return self.backbone_bytes + sum(a.size for a in self.files if a.name == self.weights)

    @property
    def explanations(self) -> list[str]:
        if self.family == "linear" and self.method != "dummy":
            return ["linear", "shap", "lime"]
        if self.family == "transformer":
            return ["masking"]
        return []

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "task": self.task,
            "family": self.family,
            "format": self.precision or ("json" if self.family == "linear" else "safetensors"),
            "method": self.method,
            "revision": self.revision,
            "version": self.version,
            "languages": list(self.policies),
            "devices": self.devices,
            "research_only": self.research_only,
            "parameters": self.parameters,
            "bytes": self.weight_bytes,
            "limit": self.limit,
            "explanations": self.explanations,
        }


class Catalog(Record):
    task: Task
    models: list[Model]

    @model_validator(mode="after")
    def unique(self) -> Self:
        if (
            not self.models
            or len({m.name for m in self.models}) != len(self.models)
            or any(m.task != self.task or m.split != split_key(self.task) for m in self.models)
        ):
            raise ValueError("Incompatible model registry")
        return self


def current(task: Task) -> tuple[Catalog, Path]:
    base = storage() / "inference" / task
    run = Run.model_validate_json(safe_child(base, "run.json").read_bytes())
    folder = safe_child(base, run.key)
    path = safe_child(folder, "catalog.json")
    if (
        run.stage != "registry"
        or run.task != task
        or run.split != split_key(task)
        or sha(path) != run.inputs["catalog"]
    ):
        raise ValueError("Registry checksum mismatch")
    catalog = Catalog.model_validate_json(path.read_bytes())
    if catalog.task != task:
        raise ValueError("Unexpected registry task")
    return catalog, folder


def count_parameters(path: Path) -> int:
    with safe_open(path, framework="pt", device="cpu") as weights:
        keys = weights.keys()
        return sum(int(np.prod(weights.get_slice(key).get_shape())) for key in keys)


def configuration(stats: dict[str, Any]) -> tuple[Calibration, dict[str, Policy]]:
    spec = stats["calibration"]
    mapping = Calibration.model_validate(spec["methods"][spec["selected"]]["fit"])
    rules = {k: Policy.model_validate(v["policy"]) for k, v in stats["languages"].items()}
    return mapping, rules


def materialize(folder: Path, source: Path, items: list[Artifact], prefix: str) -> list[Artifact]:
    result = []
    for item in items:
        relative = prefix + "/" + item.name
        dest = safe_child(folder, relative)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copyfile(safe_child(source, item.name), dest)
        asset = item.model_copy(update={"name": relative})
        asset.verify(folder)
        result.append(asset)
    return result


def sparse_models(task: Task, seed: int, work: Path, folder: Path) -> list[Model]:
    run, _, data = research_files(task, "calibration", seed, work / "calibration")
    policies = json.loads((data / "policies.json").read_bytes())
    result = []
    for section in ("classical", "search"):
        source, receipt, payload = research_files(task, section, seed, work / section)
        if (
            run.inputs[section] != source.key
            or source.configuration.get("objective", "ap") != objective(task)
            or run.inputs[section + "_receipt"] != fingerprint(receipt.model_dump())
        ):
            raise ValueError("Model calibration mismatch")
        for item in receipt.artifacts:
            if item.kind != "model":
                continue
            name = Path(item.name).stem
            if policies[name]["digest"] != item.sha256:
                raise ValueError("Invalid model digest")
            calibration, rules = configuration(policies[name])
            bundle = load_bundle(payload / item.name, item.sha256, task, split_key(task))
            assets = materialize(folder, payload, [item], section)
            result.append(
                Model(
                    name=name,
                    task=task,
                    family="linear",
                    source=source.key,
                    split=bundle.split,
                    devices=["cpu"],
                    research_only=[],
                    calibration=calibration,
                    policies=rules,
                    weights=assets[0].name,
                    files=assets,
                    method=bundle.method,
                    parameters=len(bundle.weights) + 1,
                    limit=bundle.options.max_chars,
                )
            )
    if {m.name for m in result} != set(policies):
        raise ValueError("Missing classifier")
    return result


def frozen_models(task: Task, seed: int, work: Path, folder: Path) -> list[Model]:
    run, receipt, payload = research_files(task, "minilm", seed, work / "minilm")
    spec = settings_for(task)
    if (
        run.configuration["features"] != spec.model_dump()
        or run.model_revisions.get(spec.name) != spec.revision
    ):
        raise ValueError("Incompatible MiniLM revision")
    weights = snapshot(spec.name) / "model.safetensors"
    count = count_parameters(weights)
    results = json.loads((payload / "comparison.json").read_bytes())
    models = []
    for item in receipt.artifacts:
        if item.kind != "model":
            continue
        name = Path(item.name).stem
        meta = results[name]
        if item.sha256 != meta["digest"]:
            raise ValueError("Head checksum mismatch")
        calibration, rules = configuration(meta)
        assets = materialize(folder, payload, [item], "minilm")
        frozen = name.startswith("minilm_")
        if frozen:
            head = load_head(payload / item.name, item.sha256, task, run.key)
            if head.training != meta["training"] or name != f"minilm_{head.mode}":
                raise ValueError("Wrong head training regime")
            parameters = count + len(head.weights) + 1
            limit = spec.limit
        else:
            bundle = load_bundle(payload / item.name, item.sha256, task, split_key(task))
            parameters = len(bundle.weights) + 1
            limit = bundle.options.max_chars
        models.append(
            Model(
                name=name,
                task=task,
                family="minilm" if frozen else "linear",
                source=run.key,
                split=split_key(task),
                devices=["cuda"] if frozen else ["cpu"],
                research_only=[],
                calibration=calibration,
                policies=rules,
                weights=assets[0].name,
                files=assets,
                method="logistic",
                parameters=parameters,
                limit=limit,
                backbone=spec.name if frozen else None,
                revision=spec.revision if frozen else None,
                backbone_bytes=weights.stat().st_size if frozen else 0,
            )
        )
    if {m.name for m in models} != set(results):
        raise ValueError("Missing frozen comparison")
    return models


def transformers(task: Task, seed: int, work: Path, folder: Path) -> list[Model]:
    models = []
    names = (
        list(MULTILINGUAL)
        if task == "toxicity"
        else ["student"]
        if task == "email"
        else list(NAMES)
    )
    for name in names:
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            run, receipt, payload = research_files(task, name, seed, Path(tmp), neural=True)
            backbone = compatible(run, task, name)
            snapshot(backbone, weights=False)
            calibration, rules = configuration(
                json.loads((payload / "comparison.json").read_bytes())
            )
            item = next(item for item in receipt.artifacts if item.name == "best.safetensors")
            assets = materialize(folder, payload, [item], name)
            parameters = count_parameters(payload / item.name)
            limit = run.configuration["tokens"]
            if type(limit) is not int or not 2 <= limit <= 512:
                raise ValueError("Invalid token limit")
            models.append(
                Model(
                    name=name,
                    task=task,
                    family="transformer",
                    source=run.key,
                    split=split_key(task),
                    devices=["cpu", "cuda"],
                    research_only=[],
                    calibration=calibration,
                    policies=rules,
                    weights=assets[0].name,
                    files=assets,
                    method=name,
                    parameters=parameters,
                    limit=limit,
                    backbone=backbone,
                    revision=specification(backbone).revision,
                )
            )
    return models


def portable_models(models: list[Model], work: Path, folder: Path) -> list[Model]:
    base = storage()
    result = []
    for source in SOURCES:
        parent = next(m for m in models if m.name == source)
        run = Run.model_validate_json((base / "onnx" / "sms" / source / "run.json").read_bytes())
        receipt = Receipt.model_validate_json(
            (base / "index" / run.key / "receipt.json").read_bytes()
        )
        payload = restore(base, run, receipt, work / ("onnx_" + source))
        meta = Manifest.model_validate_json((payload / "bundle.json").read_bytes())
        if (
            run.inputs["trained"] != parent.source
            or meta.trained != parent.source
            or meta.source != source
            or meta.calibration != parent.calibration
            or meta.policies != parent.policies
            or meta.split != parent.split
        ):
            raise ValueError("Incompatible ONNX export")
        stats = json.loads((payload / "parity.json").read_bytes())
        prefix = "onnx_" + source
        items = [a for a in receipt.artifacts if a.name != "parity.json"]
        assets = materialize(folder, payload, items, prefix)
        formats: tuple[Precision, ...] = (
            ("linear",) if source == "selected" else ("fp32", "fp16", "int8")
        )
        for precision in formats:
            devices: list[Device] = (
                ["cpu", "cuda"]
                if precision == "fp32"
                else ["cuda"]
                if precision == "fp16"
                else ["cpu"]
            )
            flags = [d for d in devices if stats[f"{d}_{precision}"]["status"] != "within_limits"]
            result.append(
                Model(
                    name=prefix + "_" + precision,
                    task="sms",
                    family="onnx",
                    source=run.key,
                    split=parent.split,
                    devices=devices,
                    research_only=flags,
                    calibration=meta.calibration,
                    policies=meta.policies,
                    weights=prefix + "/" + precision + ".onnx",
                    files=[
                        a
                        for a in assets
                        if not a.name.endswith(".onnx")
                        or a.name == prefix + "/" + precision + ".onnx"
                    ],
                    method=source,
                    parameters=parent.parameters,
                    limit=meta.limit,
                    precision=precision,
                )
            )
    return result


def build(task: Task, settings: Execution) -> Run:
    base = storage()
    validate_store(base)
    output = base / "inference" / task
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        work = Path(tmp)
        folder = work / "models"
        models = sparse_models(task, settings.seed, work, folder)
        models.extend(frozen_models(task, settings.seed, work, folder))
        models.extend(transformers(task, settings.seed, work, folder))
        if task == "sms":
            models.extend(portable_models(models, work, folder))
        catalog = Catalog(task=task, models=models)
        path = folder / "catalog.json"
        save(path, catalog)
        run = Run(
            task=task,
            stage="registry",
            mode="research",
            seed=settings.seed,
            source_code=code_hash(PROJECT),
            software=runtime_versions(),
            split=split_key(task),
            inputs={"catalog": sha(path), **{m.name: m.source for m in models}},
            configuration={"models": len(models)},
            model_revisions={m.backbone: m.revision for m in models if m.backbone and m.revision},
        )
        publish(base, run, {"catalog.json": (path, "configuration")})
        target = output / run.key
        if target.exists():
            if sha(target / "catalog.json") != run.inputs["catalog"]:
                raise ValueError("Existing registry mismatch")
            for model in models:
                for asset in model.files:
                    asset.verify(target)
        else:
            folder.rename(target)
        save(output / "run.json", run)
    return run


def prepare(settings: Execution) -> None:
    for task in TASKS:
        run = build(task, settings)
        print(
            json.dumps({"task": task, "run": run.key, "models": len(current(task)[0].models)}),
            flush=True,
        )
