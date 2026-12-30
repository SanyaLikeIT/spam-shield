"""Private, unscaled teacher outputs bound to the exact SMS training roster."""

import hashlib
from pathlib import Path
from typing import Any, Literal

import torch

from .backbones import BERT
from .engine import Job, predict
from .partitions import Example, serialize
from .records import Digest, Record, fingerprint, save, sha


class Targets(Record):
    teacher: Digest
    split: Digest
    roster: Digest
    labels: tuple[Literal["ham"], Literal["spam"]] = ("ham", "spam")
    scores: dict[Digest, tuple[float, float]]


def keys(rows: list[Example], teacher: str) -> list[str]:
    if not rows or len({r.uid for r in rows}) != len(rows) or any(r.language != "en" for r in rows):
        raise ValueError("Expected distinct English training IDs")
    return [fingerprint([r.uid, teacher]) for r in rows]


def roster(rows: list[Example]) -> str:
    return hashlib.sha256(serialize(sorted(rows, key=lambda r: r.uid))).hexdigest()


def collect(rows: list[Example], teacher: str, split: str, values: torch.Tensor) -> Targets:
    if (
        values.requires_grad
        or values.shape != (len(rows), 2)
        or not values.is_floating_point()
        or not torch.isfinite(values).all()
    ):
        raise ValueError("Expected two finite detached teacher logits per row")
    return Targets(
        teacher=teacher,
        split=split,
        roster=roster(rows),
        scores={
            key: (float(pair[0]), float(pair[1]))
            for key, pair in zip(keys(rows, teacher), values.tolist(), strict=True)
        },
    )


def read_targets(
    path: Path, digest: str, teacher: str, split: str, rows: list[Example]
) -> torch.Tensor:
    if path.is_symlink() or sha(path) != digest:
        raise ValueError("Teacher cache checksum mismatch")
    cache = Targets.model_validate_json(path.read_bytes())
    order = keys(rows, teacher)
    if (
        cache.teacher != teacher
        or cache.split != split
        or cache.roster != roster(rows)
        or set(cache.scores) != set(order)
    ):
        raise ValueError("Wrong teacher, split or training roster")
    result = torch.tensor([cache.scores[key] for key in order], dtype=torch.float32)
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite targets")
    return result


def freeze(path: Path, model: Any, job: Job, teacher: str, batch_size: int) -> str:
    rows = job.rows.train
    excluded = job.rows.calibration + job.rows.validation
    if (
        job.plan.name != BERT
        or job.run.task != "sms"
        or not job.run.split
        or hashlib.sha256(serialize(rows)).hexdigest() != job.run.inputs["training"]
        or {r.group for r in rows} & {r.group for r in excluded}
    ):
        raise ValueError("Expected the verified SMS teacher training subset")
    if model.training or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise RuntimeError("Teacher must be frozen before inference")
    logits = predict(model, job.train_ids, job.pad_id, job.device, batch_size)
    repeat = predict(model, job.train_ids, job.pad_id, job.device, batch_size)
    if not torch.equal(logits, repeat) or any(p.grad is not None for p in model.parameters()):
        raise RuntimeError("Teacher drift or unexpected gradients")
    save(path, collect(rows, teacher, job.run.split, logits))
    digest = sha(path)
    restored = read_targets(path, digest, teacher, job.run.split, rows[::-1])
    if not torch.equal(restored, logits.flip(0)):
        raise RuntimeError("Teacher ID alignment failed")
    return digest
