"""Model-facing access to authenticated train and dev files only."""

import hashlib
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from .records import Digest, Mode, Record, Task, canonical, fingerprint, safe_child
from .vault import PROJECT, storage

Part = Literal["train", "dev", "test", "external"]
PARTS: tuple[Part, ...] = ("train", "dev", "test", "external")
TASKS: tuple[Task, ...] = ("sms", "email", "toxicity")
LOCK = PROJECT / "configs/splits.json"


class Example(Record):
    uid: Digest
    language: Literal["en", "es", "de"]
    text: str = Field(min_length=1)
    label: Literal[0, 1]
    group: Digest


class Snapshot(Record):
    task: Task
    seed: int
    algorithm: Literal["grouped-v1"] = "grouped-v1"
    inputs: dict[str, Digest]
    files: dict[Part, Digest]
    sizes: dict[Part, int]
    assignment: Digest

    @model_validator(mode="after")
    def complete(self) -> Self:
        if (
            set(self.files) != set(PARTS)
            or set(self.sizes) != set(PARTS)
            or min(self.sizes.values()) < 1
        ):
            raise ValueError("Incomplete partition manifest")
        return self

    @property
    def key(self) -> str:
        return fingerprint(self.model_dump(mode="json"))


class Pins(Record):
    sms: Digest
    email: Digest
    toxicity: Digest


def split_key(task: Task) -> str:
    if task not in TASKS:
        raise ValueError("Unknown task")
    pins = Pins.model_validate_json(LOCK.read_bytes())
    return {"sms": pins.sms, "email": pins.email, "toxicity": pins.toxicity}[task]


def snapshot(folder: Path, task: Task, key: str) -> Snapshot:
    obj = Snapshot.model_validate_json(safe_child(folder, "manifest.json").read_bytes())
    if obj.key != key or obj.task != task:
        raise ValueError("Split manifest mismatch")
    return obj


def serialize(rows: list[Example]) -> bytes:
    return b"".join(canonical(item.model_dump()) + b"\n" for item in rows)


def _verified(data: bytes, spec: Snapshot, part: Part) -> list[Example]:
    if hashlib.sha256(data).hexdigest() != spec.files[part]:
        raise ValueError("Partition checksum mismatch")
    rows = [Example.model_validate_json(line) for line in data.splitlines()]
    if len(rows) != spec.sizes[part] or len({r.uid for r in rows}) != len(rows):
        raise ValueError("Invalid partition membership")
    return rows


def load_partition(
    task: Task, part: Part, mode: Mode, *, environment: Literal["local", "kaggle"] = "local"
) -> list[Example]:
    if (
        part not in {"train", "dev"}
        or mode not in {"pilot", "development", "simulation", "research"}
        or environment not in {"local", "kaggle"}
    ):
        raise PermissionError("Only train and dev are available to experiments")
    key = split_key(task)
    folder = safe_child(storage(), f"partitions/{key}")
    spec = snapshot(folder, task, key)
    data = safe_child(folder, f"{part}.jsonl").read_bytes()
    return _verified(data, spec, part)
