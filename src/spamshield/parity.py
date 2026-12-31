"""Preset deployment limits and margin, policy and quality comparisons on dev."""

from typing import Any

import numpy as np
from pydantic import Field, TypeAdapter
from sklearn.metrics import average_precision_score

from .calibration import Values, binary_scores
from .partitions import Example
from .portable import Manifest, Precision
from .records import Record
from .robustness import decisions
from .vault import PROJECT

LIMITS = PROJECT / "configs/onnx.json"


class Limits(Record):
    max_logit: float = Field(gt=0)
    max_probability: float = Field(gt=0, le=1)
    decision_rate: float = Field(ge=0, le=1)
    ap_loss: float = Field(ge=0, le=1)
    recall_loss: float = Field(ge=0, le=1)


def tolerances() -> dict[Precision, Limits]:
    result = TypeAdapter(dict[Precision, Limits]).validate_json(LIMITS.read_bytes())
    if set(result) != {"linear", "fp32", "fp16", "int8"}:
        raise ValueError("Incomplete ONNX tolerances")
    return result


def compare(
    dev: list[Example],
    meta: Manifest,
    expected: Values,
    actual: Values,
    limits: Limits,
    singletons: Values,
    batched: Values,
    fixture_reference: Values,
) -> dict[str, Any]:
    if (
        not dev
        or actual.shape != expected.shape
        or actual.shape != (len(dev), 2)
        or not (singletons.shape == batched.shape == fixture_reference.shape and len(batched) > 0)
    ):
        raise ValueError("Invalid parity alignment")
    y = np.asarray([r.label for r in dev])
    if set(y) != {0, 1}:
        raise ValueError("Expected both labels")
    baseline, values = [meta.calibration.predict(binary_scores(a)) for a in (expected, actual)]
    before, after = [decisions(dev, p, meta.policies) for p in (baseline, values)]
    changed = before != after
    near = np.zeros(len(y), dtype=bool)
    boundaries = {}
    for language, policy in meta.policies.items():
        subset = np.asarray([r.language == language for r in dev])
        for name, threshold in (("low", policy.low), ("high", policy.high)):
            if threshold is None:
                continue
            distance = np.abs(baseline - threshold)
            close = subset & (distance <= 0.01)
            near |= close
            boundaries[f"{language}.{name}"] = {
                "within_0.01": int(close.sum()),
                "changes": int(changed[close].sum()),
                "equal": int(np.count_nonzero(subset & (distance == 0))),
            }

    def metrics(p: Values) -> dict[str, float]:
        action = decisions(dev, p, meta.policies)
        return {
            "ap": float(average_precision_score(y, p)),
            "recall": float(np.mean(action[y == 1] != "pass")),
            "flags": float(np.sum(action == "flag")),
        }

    ref, trial = metrics(baseline), metrics(values)
    fixture_p = meta.calibration.predict(binary_scores(fixture_reference))
    single_p = meta.calibration.predict(binary_scores(singletons))
    batch_p = meta.calibration.predict(binary_scores(batched))
    fixture_error = max(
        float(np.abs(singletons - fixture_reference).max()),
        float(np.abs(batched - fixture_reference).max()),
    )
    fixture_shift = max(
        float(np.abs(single_p - fixture_p).max()), float(np.abs(batch_p - fixture_p).max())
    )
    observed = {
        "max_logit": max(float(np.abs(expected - actual).max()), fixture_error),
        "max_probability": max(float(np.abs(baseline - values).max()), fixture_shift),
        "decision_rate": float(np.mean(changed)),
        "ap_loss": ref["ap"] - trial["ap"],
        "recall_loss": ref["recall"] - trial["recall"],
    }
    failures = [k for k, v in observed.items() if v > getattr(limits, k)]
    singleton_delta = float(np.abs(batched - singletons).max())
    if (
        singleton_delta > limits.max_logit
        or np.abs(single_p - batch_p).max() > limits.max_probability
    ):
        failures.append("batch_consistency")
    rule = meta.policies["en"]
    fixture_flips = sum(
        rule.decide(float(x)) != rule.decide(float(z))
        for x, z in zip(single_p, batch_p, strict=True)
    )
    if fixture_flips:
        failures.append("batch_decision")
    return {
        "n": len(dev),
        "reference": ref,
        "observed": trial,
        "differences": observed,
        "max_dev_logit": float(np.abs(expected - actual).max()),
        "max_dev_probability": float(np.abs(baseline - values).max()),
        "decision_changes": int(changed.sum()),
        "outside_band": int(changed[~near].sum()),
        "thresholds": boundaries,
        "singleton_logit": singleton_delta,
        "singleton_decision_changes": fixture_flips,
        "limits": limits.model_dump(exclude={"schema_version"}),
        "failed": failures,
        "status": "research_only" if failures else "within_limits",
    }
