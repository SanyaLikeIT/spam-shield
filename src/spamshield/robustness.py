"""Paired effects of single edits with complete template groups resampled together."""

import re
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from .calibration import Policy, Values
from .partitions import Example

Edit = Literal["typo", "unicode", "spacing"]
EDITS: tuple[Edit, ...] = ("typo", "unicode", "spacing")
REPEATS = 1000
NAMES = ("ap", "combined_recall", "brier")


def edit(text: str, kind: Edit) -> str:
    if kind == "typo":
        for match in re.finditer(r"[^\W\d_]{4,}", text):
            i = match.start() + 1
            if text[i] != text[i + 1]:
                return text[:i] + text[i + 1] + text[i] + text[i + 2 :]
        return text
    if kind == "unicode":
        return re.sub(r"[a-zA-Z]", lambda m: chr(ord(m[0]) + 0xFEE0), text, count=1)
    if kind == "spacing":
        return re.sub(r"(?<=\S) (?=\S)", "  ", text, count=1)
    raise ValueError("Unsupported text edit")


def decisions(rows: list[Example], prob: Values, rules: dict[str, Policy]) -> NDArray[np.str_]:
    return np.array([rules[r.language].decide(float(p)) for r, p in zip(rows, prob, strict=True)])


def _statistics(y: Values, p: Values, action: NDArray[np.str_]) -> Callable[[Values], Values]:
    # Sort once per variant. Tied scores must enter precision and recall together.
    order = np.argsort(-p, kind="stable")
    ends = np.flatnonzero(np.r_[np.diff(p[order]) != 0, True])
    label = y[order]
    found = label * (action[order] != "pass")
    error = (label - p[order]) ** 2

    def compute(weights: Values) -> Values:
        w = weights[:, order]
        population = w.sum(axis=1)
        positives = w @ label
        counts = w.cumsum(axis=1)[:, ends]
        tp = (w * label).cumsum(axis=1)[:, ends]
        precision = np.divide(tp, counts, out=np.zeros_like(tp), where=counts > 0)
        numerator = (np.diff(tp, axis=1, prepend=0) * precision).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ap = np.where((positives > 0) & (population > positives), numerator / positives, np.nan)
            return np.column_stack((ap, (w @ found) / positives, (w @ error) / population))

    return compute


def interval(samples: Values) -> dict[str, Any]:
    valid = samples[np.isfinite(samples)]
    return {
        "undefined": len(samples) - len(valid),
        "ci95": np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
    }


def paired(
    rows: list[Example],
    original: Values,
    changed: Values,
    rules: dict[str, Policy],
    seed: int,
    repeats: int = REPEATS,
) -> dict[str, Any]:
    if not rows or repeats < 1 or any(v.shape != (len(rows),) for v in (original, changed)):
        raise ValueError("Expected aligned nonempty score pairs")
    before, after = decisions(rows, original, rules), decisions(rows, changed, rules)
    labels = np.asarray([r.label for r in rows], dtype=np.float64)
    languages = np.asarray([r.language for r in rows])
    masks = {str(k): languages == k for k in sorted(set(languages))}
    masks["pooled"] = np.ones(len(rows), dtype=bool)
    _, group = np.unique([r.group for r in rows], return_inverse=True)
    total = int(group.max()) + 1
    rng = np.random.default_rng(seed)
    tables = {}
    for key, select in masks.items():
        y = labels[select]
        if set(y) != {0, 1}:
            raise ValueError("Both classes required within every language")
        tables[key] = [
            _statistics(y, scores[select], act[select])
            for scores, act in [(original, before), (changed, after)]
        ]
    results: dict[str, Any] = {}
    samples: dict[str, list[Values]] = {k: [] for k in masks}
    for start in range(0, repeats, 32):
        draws = rng.integers(0, total, size=(min(32, repeats - start), total))
        counts = np.asarray([np.bincount(sample, minlength=total) for sample in draws], dtype=float)
        weights = counts[:, group]
        for key, select in masks.items():
            baseline, edited = tables[key]
            if start == 0:
                unit = np.ones((1, int(select.sum())))
                results[key] = {
                    "n": int(select.sum()),
                    "groups": len(set(group[select])),
                    "decision_change": float(np.mean(before[select] != after[select])),
                    "mean_abs_shift": float(np.mean(np.abs(original[select] - changed[select]))),
                    "original": dict(zip(NAMES, baseline(unit)[0].tolist(), strict=True)),
                    "edited": dict(zip(NAMES, edited(unit)[0].tolist(), strict=True)),
                }
            w = weights[:, select]
            samples[key].append(edited(w) - baseline(w))
    languages_only = [k for k in masks if k != "pooled"]
    results["macro"] = {
        key: float(np.mean([results[k][key] for k in languages_only]))
        for key in ("decision_change", "mean_abs_shift")
    }
    for phase in ("original", "edited"):
        results["macro"][phase] = {
            metric: float(np.mean([results[k][phase][metric] for k in languages_only]))
            for metric in NAMES
        }
    deltas = {key: np.concatenate(parts) for key, parts in samples.items()}
    deltas["macro"] = np.mean([deltas[k] for k in languages_only], axis=0)
    for key, draws_by_metric in deltas.items():
        row = results[key]
        row["delta"] = {
            metric: {
                "estimate": row["edited"][metric] - row["original"][metric],
                **interval(draws_by_metric[:, j]),
            }
            for j, metric in enumerate(NAMES)
        }
    return results
