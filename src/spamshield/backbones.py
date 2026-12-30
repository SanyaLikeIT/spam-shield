"""Pinned, data-only inputs for the Transformer experiments."""

from pathlib import Path
from typing import Any

from pydantic import Field, TypeAdapter

from .acquire import acquire
from .records import Digest, Record, safe_child, sha
from .vault import PROJECT, storage, validate_store

BERT = "google-bert/bert-base-uncased"
DISTIL = "distilbert/distilbert-base-uncased"
ROBERTA = "FacebookAI/roberta-base"
XLM = "FacebookAI/xlm-roberta-base"
REGISTRY = PROJECT / "configs/models.json"


class File(Record):
    sha256: Digest
    size: int = Field(gt=0)


class Backbone(Record):
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    license: str
    files: dict[str, File]


def specification(name: str) -> Backbone:
    catalog = TypeAdapter(dict[str, Backbone]).validate_json(REGISTRY.read_bytes())
    if name not in catalog:
        raise ValueError("Unregistered model")
    return catalog[name]


def snapshot(name: str, *, weights: bool = True, download: bool = False) -> Path:
    spec = specification(name)
    base = storage()
    validate_store(base)
    folder = safe_child(base, f"pretrained/{spec.revision}")
    for file, entry in spec.files.items():
        path = safe_child(folder, file)
        if file == "model.safetensors" and not weights:
            continue
        if not path.exists() and download:
            url = f"https://huggingface.co/{name}/resolve/{spec.revision}/{file}"
            acquire(url, path, entry.sha256, entry.size)
        if not path.is_file() or path.stat().st_size != entry.size or sha(path) != entry.sha256:
            raise ValueError(f"Missing or invalid pinned file {name}/{file}")
    for item in folder.rglob("*"):
        if item.is_symlink() or (
            item.is_file() and item.relative_to(folder).as_posix() not in spec.files
        ):
            raise ValueError("Unexpected model file")
    return folder


def tokenizer(name: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
        snapshot(name, weights=False), trust_remote_code=False, use_fast=True, local_files_only=True
    )
