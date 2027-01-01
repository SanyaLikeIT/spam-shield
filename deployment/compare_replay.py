"""Verify every frozen population against a separately trained local replay."""

import math
from typing import Any

from spamshield.freeze import LOCK, read_freeze
from spamshield.records import atomic, canonical, sha
from spamshield.reporting import latest, materialize, public_data
from spamshield.vault import storage


def compare(reference: Any, replay: Any, tolerance: float) -> dict[str, Any]:
    errors = []
    maximum = 0.0
    count = 0
    decisions = 0

    def visit(a: Any, b: Any, path: str) -> None:
        nonlocal maximum, count, decisions
        if type(a) is not type(b):
            errors.append(path)
        elif isinstance(a, dict):
            if a.keys() != b.keys():
                errors.append(path)
            for k, v in a.items():
                if k in b:
                    visit(v, b[k], path + "/" + str(k))
        elif isinstance(a, list):
            if len(a) != len(b):
                errors.append(path)
            else:
                for i, (left, right) in enumerate(zip(a, b, strict=True)):
                    visit(left, right, path + "/" + str(i))
        elif isinstance(a, float):
            count += 1
            if math.isfinite(a) and math.isfinite(b):
                maximum = max(maximum, abs(a - b))
            if not math.isclose(a, b, abs_tol=tolerance, rel_tol=0) or not math.isfinite(b):
                errors.append(path)
        elif a != b:
            errors.append(path)
        elif path.endswith("/decision_digest"):
            decisions += 1

    visit(reference, replay, "")
    return {
        "mismatches": errors,
        "max_abs_error": maximum,
        "numeric_checks": count,
        "decision_digests_matched": decisions,
    }


def main() -> None:
    lock = read_freeze(LOCK)
    tolerance = lock["plan"]["replay"]["absolute_metric_tolerance"]
    tasks = {}
    for initial, run in zip(public_data(), latest(), strict=True):
        if not run.configuration["repeat"] or run.key == initial["run"]:
            raise ValueError("An independent repeat is required")
        replica = materialize(run, lock, False)
        keys = (
            "split",
            "audit",
            "populations",
            "paired",
            "exports",
            "synthetic",
            "edits",
            "quality",
        )
        observed = compare({k: initial[k] for k in keys}, {k: replica[k] for k in keys}, tolerance)
        tasks[run.task] = {
            "initial": initial["run"],
            "replay": run.key,
            "initial_gpu": initial["gpu"],
            "replay_gpu": replica["gpu"],
            **observed,
        }
    result = {"freeze": sha(LOCK), "tolerance": tolerance, "tasks": tasks}
    atomic(storage() / "replay/comparison.json", canonical(result))
    if any(v["mismatches"] or not v["decision_digests_matched"] for v in tasks.values()):
        raise RuntimeError("Reproduction differs. Inspect replay/comparison.json")
    print(canonical(result).decode())


if __name__ == "__main__":
    main()
