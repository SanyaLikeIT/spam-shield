"""One resident model, explicit devices and a text-free prediction contract."""

import gc
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import Field, field_validator

from .attribution import contributions, local_effects, masking
from .backbones import specification, tokenizer
from .batches import encode
from .calibration import Values
from .diagnostics import select_device
from .embeddings import Encoder, settings_for
from .linear import load_bundle, sparse
from .minilm import load_head
from .partitions import TASKS, Example
from .portable import Manifest, Portable
from .records import Digest, Record, Task, fingerprint, safe_child
from .registry import Model, current
from .settings import Device, Execution
from .telemetry import Telemetry
from .transformer import Transformer, load_classifier

Language = Literal["en", "es", "de"]


class Unavailable(RuntimeError):
    pass


class Message(Record):
    text: str = Field(min_length=1, max_length=16384, repr=False)
    language: Language

    @field_validator("text")
    @classmethod
    def content(cls, text: str) -> str:
        if not text.strip() or "\0" in text:
            raise ValueError("Invalid input")
        return text

    def example(self) -> Example:
        return Example(
            uid="0" * 64, group="0" * 64, text=self.text, language=self.language, label=0
        )


class Choice(Record):
    task: Task
    model: str = Field(pattern="^[a-z0-9_]{1,80}$")
    device: Device


class Request(Choice):
    message: Message


class Prediction(Choice):
    version: Digest
    policy_version: Digest
    language: Language
    score: float = Field(ge=0, le=1)
    label: Literal["ham", "spam", "non_toxic", "toxic"]
    decision: Literal["pass", "review", "flag"]
    explanations: list[str]
    research_only: bool


def available(device: Device, index: int) -> bool:
    return device == "cpu" or (torch.cuda.is_available() and index < torch.cuda.device_count())


def models(settings: Execution) -> dict[str, Any]:
    items = []
    missing = []
    for task in TASKS:
        try:
            catalog, folder = current(task)
        except (OSError, ValueError, KeyError):
            missing.append(task)
            continue
        for model in catalog.models:
            try:
                present = all(
                    safe_child(folder, a.name).stat().st_size == a.size for a in model.files
                )
            except (OSError, ValueError):
                present = False
            devices = [d for d in model.devices if present and available(d, settings.cuda_index)]
            items.append({**model.info(), "available_devices": devices})
    return {"models": items, "unavailable_tasks": missing}


class Loaded:
    def __init__(self, meta: Model, folder: Path, device: Device, settings: Execution):
        if device not in meta.devices or not available(device, settings.cuda_index):
            raise Unavailable("Requested device is unavailable for this model")
        self.device = select_device(device, settings.cuda_index)
        self.meta = meta
        self.version = meta.version
        self.policy_versions = {
            k: fingerprint([meta.calibration.model_dump(), v.model_dump()])
            for k, v in meta.policies.items()
        }
        for artifact in meta.files:
            artifact.verify(folder)
        path = safe_child(folder, meta.weights)
        digest = next(a.sha256 for a in meta.files if a.name == meta.weights)
        if meta.backbone and specification(meta.backbone).revision != meta.revision:
            raise ValueError("Revision mismatch")
        if meta.family == "linear":
            self.bundle = load_bundle(path, digest, meta.task, meta.split)
            self.features = self.bundle.transformer()
            self.coef = np.asarray(self.bundle.weights)
        elif meta.family == "transformer" and meta.backbone:
            self.neural = Transformer(
                load_classifier(meta.backbone, path, digest, self.device),
                tokenizer(meta.backbone),
                meta.calibration,
                meta.policies,
                self.device,
                meta.limit,
                8,
            )
        elif meta.family == "minilm":
            self.head = load_head(path, digest, meta.task, meta.source)
            self.encoder = Encoder(settings_for(meta.task), self.device, False)
        elif meta.family == "onnx" and meta.precision:
            manifest = Manifest.model_validate_json((path.parent / "bundle.json").read_bytes())
            if (
                manifest.calibration != meta.calibration
                or manifest.policies != meta.policies
                or manifest.source != meta.method
                or manifest.task != meta.task
                or manifest.split != meta.split
            ):
                raise ValueError("ONNX registry mismatch")
            self.portable = Portable(
                path.parent, manifest, meta.precision, device, settings.cuda_index, settings.threads
            )
        else:
            raise ValueError("Unknown format")

    def probability(self, items: Sequence[Message | Example]) -> Values:
        if not items or any(m.language not in self.meta.policies for m in items):
            raise ValueError("Unsupported input language or empty batch")
        texts = [m.text for m in items]

        def examples() -> list[Example]:
            return [m.example() if isinstance(m, Message) else m for m in items]

        if self.meta.family == "linear":
            margins = sparse(self.features.transform(texts)) @ self.coef + self.bundle.bias
        elif self.meta.family == "transformer":
            margins = self.neural.score(examples())
        elif self.meta.family == "minilm":
            ids = encode(self.encoder.tok, examples(), self.meta.limit)
            margins = self.head.score(self.encoder.transform(ids, 16))
        elif self.meta.family == "onnx":
            return self.portable.probability(texts)
        else:
            raise Unavailable("Unsupported format")
        return self.meta.calibration.predict(np.asarray(margins, dtype=np.float64))

    def predict(self, items: list[Message]) -> list[Prediction]:
        if not 1 <= len(items) <= 1000:
            raise ValueError("Invalid batch size")
        result = []
        for start in range(0, len(items), 16):
            batch = items[start : start + 16]
            probabilities = self.probability(batch)
            for msg, p in zip(batch, probabilities, strict=True):
                task = self.meta.task
                label: Literal["ham", "spam", "non_toxic", "toxic"]
                if task == "toxicity":
                    label = "toxic" if p >= 0.5 else "non_toxic"
                else:
                    label = "spam" if p >= 0.5 else "ham"
                device: Device = "cuda" if self.device.type == "cuda" else "cpu"
                result.append(
                    Prediction(
                        task=task,
                        model=self.meta.name,
                        device=device,
                        version=self.version,
                        policy_version=self.policy_versions[msg.language],
                        language=msg.language,
                        score=float(p),
                        label=label,
                        decision=self.meta.policies[msg.language].decide(float(p)),
                        explanations=self.meta.explanations,
                        research_only=device in self.meta.research_only,
                    )
                )
        return result

    def explain(self, item: Message, method: str) -> dict[str, Any]:
        if item.language not in self.meta.policies or method not in self.meta.explanations:
            raise ValueError("Explanation unavailable")
        if method == "linear":
            return contributions(self.bundle, item.text)
        if method == "masking":
            return masking(self.neural, item.example())
        text = item.text[: self.meta.limit]
        data = local_effects(
            text, lambda variants: self.meta.calibration.predict(self.bundle.score(variants))
        )
        return {
            "spans": data["spans"],
            "evaluations": data["evaluations"],
            "probability": data["probability"],
            **data[method],
        }


class Runtime:
    """The owner serializes requests. A switch releases the old weights before loading."""

    def __init__(self, settings: Execution, telemetry: Telemetry | None = None):
        self.telemetry = telemetry
        self.settings = settings
        self.loaded: Loaded | None = None
        self.choice: Choice | None = None
        torch.set_num_threads(settings.threads)

    def unload(self) -> None:
        gpu = self.loaded is not None and self.loaded.device.type == "cuda"
        self.loaded = None
        self.choice = None
        gc.collect()
        if gpu:
            torch.cuda.empty_cache()

    def get(self, choice: Choice) -> Loaded:
        if self.choice == choice and self.loaded is not None:
            return self.loaded
        if self.loaded is not None:
            self.unload()
        start = time.perf_counter()
        try:
            catalog, folder = current(choice.task)
            selected = next((m for m in catalog.models if m.name == choice.model), None)
            if selected is None:
                raise Unavailable("Unknown model for the selected task")
            self.loaded = Loaded(selected, folder, choice.device, self.settings)
        except Unavailable:
            raise
        except (OSError, KeyError, ValueError, RuntimeError, ImportError):
            raise Unavailable("Model files, device or runtime are unavailable") from None
        finally:
            if self.telemetry:
                self.telemetry.loaded(choice, time.perf_counter() - start, self.loaded is not None)
        self.choice = choice
        return self.loaded

    def predict(self, choice: Choice, items: list[Message]) -> list[Prediction]:
        predictions = self.get(choice).predict(items)
        if self.telemetry:
            for item, prediction in zip(items, predictions, strict=True):
                self.telemetry.observe(item, prediction)
        return predictions

    def one(self, request: Request) -> Prediction:
        choice = Choice(task=request.task, model=request.model, device=request.device)
        return self.predict(choice, [request.message])[0]


def cli(settings: Execution, action: str) -> int:
    if action == "models":
        print(json.dumps(models(settings)))
        return 0
    runtime = Runtime(settings)
    try:
        raw = sys.stdin.buffer.read(131073)
        if len(raw) > 131072:
            raise ValueError("Input too large")
        request = Request.model_validate_json(raw)
        start = time.perf_counter()
        result = runtime.one(request)
        print(
            json.dumps(
                {
                    "prediction": result.model_dump(),
                    "elapsed_ms": (time.perf_counter() - start) * 1000,
                }
            )
        )
        return 0
    except Unavailable as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception:
        print("Invalid request or inference failure", file=sys.stderr)
        return 1
    finally:
        runtime.unload()
