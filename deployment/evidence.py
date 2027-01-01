"""Publish an aggregate receipt for a verified local run and check it offline."""

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

from spamshield.freeze import LOCK, read_freeze
from spamshield.records import atomic, canonical, code_hash, fingerprint, safe_child, sha
from spamshield.reporting import public_data
from spamshield.vault import PROJECT, storage

from .reproduce import STEPS, check_history, identity

PUBLIC = PROJECT / "results/reproduction.json"


def record(base: Path) -> dict[str, Any]:
    state = json.loads((base / "replay/state.json").read_bytes())
    check_history(state, identity(), base)
    if state["active"] is not None or len(state["steps"]) != len(STEPS):
        raise ValueError("Incomplete local run")
    comparison = json.loads((base / "replay/comparison.json").read_bytes())
    hardware = state["identity"]["hardware"]
    steps = [
        {
            "name": step["name"],
            "seconds": step["seconds"],
            "artifacts": len(step["evidence"]),
            "digest": fingerprint(step["evidence"]),
        }
        for step in state["steps"]
    ]
    receipt = {
        "scope": "Local CPU and CUDA. The SMS notebook ran locally. CI only verifies this receipt.",
        "hardware": hardware,
        "device_digest": fingerprint(hardware),
        "code": state["identity"]["code"],
        "inputs": state["identity"]["inputs"],
        "steps": steps,
        "comparison": comparison,
        "state_digest": fingerprint(state),
    }
    return {**receipt, "checksum": fingerprint(receipt)}


def verify(receipt: dict[str, Any]) -> None:
    if receipt.get("checksum") != fingerprint(
        {k: v for k, v in receipt.items() if k != "checksum"}
    ):
        raise ValueError("Invalid receipt checksum")
    lock = read_freeze(LOCK)
    hardware = receipt["hardware"]
    comparison = receipt["comparison"]
    required = {
        "deployment/reproduce.py",
        "deployment/compare_replay.py",
        "Makefile",
        "results/manifest.json",
        "notebooks/sms.ipynb",
        "frontend/public/development.json",
        "frontend/public/test.json",
        *(str(p.relative_to(PROJECT)) for p in (PROJECT / "configs").rglob("*") if p.is_file()),
    }
    if (
        receipt["code"] != code_hash(PROJECT)
        or fingerprint(hardware) != receipt["device_digest"]
        or not hardware["cuda"]["gpu"]
        or hardware["cpu"]["device"] != "cpu"
        or not hardware["cuda"]["device"].startswith("cuda:")
        or not hardware["cuda"]["cuda_build"]
        or required != receipt["inputs"].keys()
        or comparison["tasks"].keys() != lock["tasks"].keys()
        or [step["name"] for step in receipt["steps"]] != list(STEPS)
        or any(
            not math.isfinite(step["seconds"])
            or step["seconds"] <= 0
            or step["artifacts"] <= 0
            or not re.fullmatch("[0-9a-f]{64}", step["digest"])
            for step in receipt["steps"]
        )
        or comparison["freeze"] != sha(LOCK)
        or comparison["tolerance"] != lock["plan"]["replay"]["absolute_metric_tolerance"]
    ):
        raise ValueError("Stale or incomplete reproduction receipt")
    for path, digest in receipt["inputs"].items():
        if sha(safe_child(PROJECT, path)) != digest:
            raise ValueError("Reproduction input changed")
    for result in public_data():
        task = result["task"]
        entry = comparison["tasks"][task]
        expected = sum(
            "decision_digest" in row
            for population in result["populations"].values()
            for model in population.values()
            for row in model.values()
        )
        if (
            entry["initial"] != result["run"]
            or entry["initial_gpu"] != result["gpu"]
            or entry["initial"] == entry["replay"]
            or not re.fullmatch("[0-9a-f]{64}", entry["replay"])
            or entry["decision_digests_matched"] != expected
            or entry["mismatches"]
            or entry["replay_gpu"] != hardware["cuda"]["gpu"]
            or entry["numeric_checks"] <= 0
            or not 0 <= entry["max_abs_error"] <= comparison["tolerance"]
        ):
            raise ValueError("Reproduction comparison failed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--record", action="store_true", help="Save an aggregate receipt in the private store"
    )
    args = parser.parse_args()
    receipt = record(storage()) if args.record else json.loads(PUBLIC.read_bytes())
    verify(receipt)
    if args.record:
        atomic(storage() / "replay/reproduction.json", canonical(receipt) + b"\n")
    print("Reproduction receipt verified", fingerprint(receipt))


if __name__ == "__main__":
    main()
