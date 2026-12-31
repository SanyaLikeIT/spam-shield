"""Grouped neural splits and dynamic padding for single text classifiers."""

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .grouping import grouped_folds
from .partitions import Example
from .records import Task

LENGTHS: dict[Task, int] = {"sms": 128, "email": 512, "toxicity": 192}


@dataclass(frozen=True)
class Inner:
    train: list[Example]
    validation: list[Example]
    calibration: list[Example]

    def english(self) -> "Inner":
        selected = [
            [r for r in part if r.language == "en"]
            for part in (self.train, self.validation, self.calibration)
        ]
        if any({r.label for r in part} != {0, 1} for part in selected):
            raise ValueError("English subsets require both classes")
        return Inner(*selected)


def _sample(rows: list[Example], count: int, seed: int) -> list[Example]:
    strata: dict[tuple[str, int], list[Example]] = defaultdict(list)
    for row in rows:
        strata[row.language, row.label].append(row)
    rng = random.Random(seed)
    return [row for group in strata.values() for row in rng.sample(group, min(count, len(group)))]


def inner_split(rows: list[Example], seed: int, *, pilot: bool) -> Inner:
    folds = grouped_folds(rows, seed, 10)
    train = [rows[i] for fold in folds[2:] for i in fold]
    validation = [rows[i] for i in folds[0]]
    calibration = [rows[i] for i in folds[1]]
    if pilot:
        train = _sample(train, 32, seed)
        validation = _sample(validation, 12, seed)
    return Inner(train, validation, calibration)


def encode(tok: Any, rows: list[Example], length: int) -> list[list[int]]:
    if length < 2 or not rows:
        raise ValueError("Invalid input or token budget")
    result: list[list[int]] = []
    for start in range(0, len(rows), 64):
        encoded = tok(
            [r.text for r in rows[start : start + 64]],
            padding=False,
            truncation=True,
            max_length=length,
            return_attention_mask=False,
            return_token_type_ids=False,
            verbose=False,
        )
        result.extend(encoded["input_ids"])
    if len(result) != len(rows) or any(not ids or len(ids) > length for ids in result):
        raise ValueError("Tokenization mismatch")
    return result


def truncation(tok: Any, rows: list[Example], limits: list[int]) -> dict[str, Any]:
    lengths: list[int] = []
    for start in range(0, len(rows), 32):
        tokens = tok(
            [row.text for row in rows[start : start + 32]],
            padding=False,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
            verbose=False,
        )
        lengths.extend(map(len, tokens["input_ids"]))
    counts = np.asarray(lengths)
    if len(lengths) != len(rows) or not lengths:
        raise ValueError("Missing lengths")
    return {
        "rows": len(lengths),
        "median": float(np.median(counts)),
        "p95": float(np.percentile(counts, 95)),
        "max": max(lengths),
        "truncated": {str(n): int((counts > n).sum()) for n in limits},
        "lost_tokens": {str(n): int(np.maximum(0, counts - n).sum()) for n in limits},
    }


def pad(batch: list[list[int]], pad_id: int, device: torch.device) -> dict[str, torch.Tensor]:
    if not batch or any(not row for row in batch):
        raise ValueError("Empty batch or sequence")
    width = max(map(len, batch))
    ids = [row + [pad_id] * (width - len(row)) for row in batch]
    masks = [[1] * len(row) + [0] * (width - len(row)) for row in batch]
    return {
        "input_ids": torch.tensor(ids, device=device),
        "attention_mask": torch.tensor(masks, device=device),
    }


def order(size: int, seed: int, epoch: int) -> list[int]:
    indices = list(range(size))
    random.Random(seed + epoch).shuffle(indices)
    return indices
