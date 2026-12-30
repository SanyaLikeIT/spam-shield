"""Reproducible starting weights and exact SMS optimizer batches."""

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
from pydantic import Field

from .batches import order
from .checkpoints import best_weights, verified
from .records import Digest, Record, fingerprint, save, sha

if TYPE_CHECKING:
    from .engine import Job


class Design(Record):
    initial: Digest
    seed: int
    split: Digest
    preprocessing: Digest
    tokens: Digest
    rate: float
    optimizer: Literal["AdamW"]
    scheduler: Literal["linear"]
    microbatch: int = Field(gt=0)
    effective: int = Field(gt=0)
    updates: int = Field(gt=0)
    epochs: list[list[list[Digest]]]


def schedule(ids: list[str], seed: int, epochs: int, effective: int) -> list[list[list[str]]]:
    if not ids or len(set(ids)) != len(ids) or not 1 <= epochs <= 3 or effective < 1:
        raise ValueError("Invalid training IDs or update budget")
    result = []
    for epoch in range(epochs):
        permutation = order(len(ids), seed, epoch)
        result.append(
            [
                [ids[i] for i in permutation[k : k + effective]]
                for k in range(0, len(ids), effective)
            ]
        )
    return result


def design(job: "Job", initial: str, micro: int) -> Design:
    if not job.run.split or not job.plan.paired:
        raise ValueError("Expected paired SMS experiment")
    ids = [r.uid for r in job.rows.train]
    epochs = schedule(ids, job.run.seed, job.plan.epochs, job.plan.effective)
    return Design(
        initial=initial,
        seed=job.run.seed,
        split=job.run.split,
        preprocessing=job.run.inputs["backbone"],
        tokens=fingerprint(job.train_ids),
        rate=job.plan.rate,
        optimizer="AdamW",
        scheduler="linear",
        microbatch=micro,
        effective=job.plan.effective,
        updates=job.steps * job.plan.epochs,
        epochs=epochs,
    )


def capture(folder: Path, model: torch.nn.Module, job: "Job", micro: int) -> str:
    initial = best_weights(folder, model)
    save(folder / "design.json", design(job, initial, micro))
    return sha(folder / "design.json")


def validate_design(path: Path, digest: str, job: "Job", micro: int, updates: int) -> Design:
    if path.is_symlink() or sha(path) != digest:
        raise ValueError("Invalid experiment design digest")
    pair = Design.model_validate_json(path.read_bytes())
    if pair != design(job, pair.initial, micro) or pair.updates != updates:
        raise ValueError("Different tokenization, order or optimizer schedule")
    return pair


def initial_weights(folder: Path, job: "Job", micro: int, updates: int, digest: str) -> Path:
    path = folder / "design.json"
    pair = validate_design(path, digest, job, micro, updates)
    return verified(folder, pair.initial, ".safetensors")
