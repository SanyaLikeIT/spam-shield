"""Paired development comparisons using complete template groups."""

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from .calibration import Values
from .partitions import Example
from .records import fingerprint


def dev_scores(folder: Path, rows: list[Example]) -> tuple[Values, dict[str, Any]]:
    data = json.loads((folder / "dev.json").read_bytes())
    summary = json.loads((folder / "comparison.json").read_bytes())
    expected = fingerprint([r.uid for r in rows])
    if data["order"] != expected or summary["dev_order"] != expected:
        raise ValueError("Incompatible development order")
    scores = np.asarray(data["margins"], dtype=np.float64)
    if scores.shape != (len(rows),) or not np.isfinite(scores).all():
        raise ValueError("Malformed development scores")
    ap = float(average_precision_score([r.label for r in rows], scores))
    if ap != summary["ap"]["pooled"]:
        raise ValueError("Inconsistent dev average precision")
    en = summary["languages"]["en"]
    return scores, {
        "ap": ap,
        "flags": en["dev"]["flags"],
        "review": en["dev"]["review"],
        "combined": en["dev"]["combined"],
        "calibration": summary["calibration"]["selected"],
        "brier": en["reliability"]["brier"],
        "ece": en["reliability"]["ece"],
    }


def paired_ap(
    rows: list[Example], scores: dict[str, Values], candidate: str, seed: int, repeats: int = 1000
) -> dict[str, Any]:
    if candidate not in scores or len(scores) < 2 or repeats < 1 or not rows:
        raise ValueError("Missing models or observations")
    if any(v.shape != (len(rows),) or not np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Unaligned scores")
    y = np.asarray([r.label for r in rows], dtype=np.int64)
    if len(set(y)) != 2:
        raise ValueError("Both classes required")
    _, groups = np.unique([r.group for r in rows], return_inverse=True)
    count = int(groups.max()) + 1
    rng = np.random.default_rng(seed)
    point = {k: float(average_precision_score(y, v)) for k, v in scores.items()}
    draws: dict[str, list[float]] = {k: [] for k in scores if k != candidate}
    invalid = 0
    for _ in range(repeats):
        weights = np.bincount(rng.integers(0, count, size=count), minlength=count)[groups]
        if not weights[y == 1].sum() or not weights[y == 0].sum():
            invalid += 1
            continue
        result = {
            k: float(average_precision_score(y, v, sample_weight=weights))
            for k, v in scores.items()
        }
        for name in draws:
            draws[name].append(result[candidate] - result[name])
    return {
        "groups": count,
        "repeats": repeats,
        "seed": seed,
        "undefined": invalid,
        "candidate": candidate,
        "contrasts": {
            name: {
                "delta": point[candidate] - point[name],
                "interval": np.quantile(values, [0.025, 0.975]).tolist() if values else None,
            }
            for name, values in draws.items()
        },
    }
