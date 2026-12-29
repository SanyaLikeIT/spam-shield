"""Portable experiment identities and safe local JSON records."""

import hashlib
import json
import os
import platform
import tempfile
from datetime import date
from importlib.metadata import distributions
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Task = Literal["sms", "email", "toxicity"]
Mode = Literal["fixture", "pilot", "development", "simulation", "research", "final"]


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(data: object) -> bytes:
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def fingerprint(data: object) -> str:
    return hashlib.sha256(canonical(data)).hexdigest()


def atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, path)


def save(path: Path, data: BaseModel) -> None:
    atomic(path, canonical(data.model_dump(mode="json")) + b"\n")


def safe_child(folder: Path, name: str) -> Path:
    relative = Path(name)
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or not relative.parts
        or name != relative.as_posix()
    ):
        raise ValueError("Invalid relative artifact name")
    path = folder
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("Artifact links are unsupported")
    return path


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)
    schema_version: Literal[1] = 1


class Source(Record):
    task: Task
    name: str = Field(min_length=1)
    authors: str = Field(min_length=1)
    url: str = Field(pattern="^https://")
    license: str = Field(min_length=1)
    retrieved: date
    revision: str = Field(min_length=1)
    sha256: Digest
    format: str = Field(min_length=1)
    changes: list[str]
    rows: int = Field(gt=0)
    purpose: Literal["primary", "external"]
    labels: dict[str, int]

    @model_validator(mode="after")
    def binary(self) -> Self:
        if set(self.labels.values()) != {0, 1}:
            raise ValueError("Explicit binary label semantics required")
        return self


class Artifact(Record):
    name: str
    kind: Literal["source", "model", "report", "configuration", "fixture", "dataset"]
    sha256: Digest
    size: int = Field(ge=0)
    revision: str = Field(min_length=1)

    @classmethod
    def from_file(
        cls,
        folder: Path,
        name: str,
        kind: Literal["source", "model", "report", "configuration", "fixture", "dataset"],
        revision: str = "1",
    ) -> Self:
        path = safe_child(folder, name)
        if not path.is_file():
            raise ValueError("Missing artifact")
        return cls(
            name=name, kind=kind, sha256=sha(path), size=path.stat().st_size, revision=revision
        )

    def verify(self, folder: Path) -> None:
        if type(self).from_file(folder, self.name, self.kind, self.revision) != self:
            raise ValueError("Artifact digest mismatch")


class Run(Record):
    task: Task
    stage: str = Field(pattern=r"^[a-z0-9_-]+$")
    mode: Mode
    seed: int = Field(ge=0)
    source_code: Digest
    software: dict[str, str]
    configuration: dict[str, JsonValue]
    inputs: dict[str, Digest]
    split: Digest | None
    model_revisions: dict[str, str]

    @property
    def key(self) -> str:
        return fingerprint(self.model_dump(mode="json"))


class Report(Record):
    run: Run
    device: str
    wall_seconds: float = Field(ge=0)
    peak_ram_mib: float = Field(gt=0)
    peak_vram_mib: float | None = Field(ge=0)
    parameters: dict[str, JsonValue]
    metrics: dict[str, float | None]
    intervals: dict[str, tuple[float, float] | None]
    failures: list[str]


class Receipt(Record):
    key: Digest
    artifacts: list[Artifact]

    @model_validator(mode="after")
    def unique(self) -> Self:
        if not self.artifacts or len({a.name for a in self.artifacts}) != len(self.artifacts):
            raise ValueError("Empty or duplicate artifact list")
        return self

    def verify(self, folder: Path) -> None:
        for obj in self.artifacts:
            obj.verify(folder)
        if {
            p.relative_to(folder).as_posix()
            for p in folder.rglob("*")
            if p.is_file() or p.is_symlink()
        } != {obj.name for obj in self.artifacts}:
            raise ValueError("Unexpected payload entry")


def runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        **{
            dist.metadata["Name"].lower(): dist.version
            for dist in distributions()
            if "Name" in dist.metadata
        },
    }


def code_hash(root: Path) -> str:
    files = [
        root / "uv.lock",
        root / "pyproject.toml",
        *sorted((root / "src/spamshield").rglob("*.py")),
        *sorted((root / "pipelines").rglob("*.yaml")),
    ]
    return fingerprint({str(p.relative_to(root)): sha(p) for p in files})
