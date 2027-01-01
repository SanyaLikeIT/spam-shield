"""Resumable research runner. Only a verified prefix of this plan may be reused."""

import argparse
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from spamshield.records import Run, atomic, canonical, code_hash, fingerprint, safe_child, sha
from spamshield.vault import PROJECT, storage, validate_store

TASKS = ("sms", "email", "toxicity")
TRAIN = {
    "pilot": "control",
    "teacher": "teacher",
    "student-sms": "student",
    "student-email": "student",
    "distill": "distilled",
    "roberta": "roberta",
    "xlm-english": "xlm_english",
    "xlm-pooled": "xlm_pooled",
}
STEPS = (
    "verify-public",
    "data",
    "audit",
    "audit-splits",
    "classical",
    "tune",
    "calibrate",
    "lengths",
    "pilot",
    "minilm",
    "teacher",
    "student-sms",
    "distill",
    "roberta",
    "student-email",
    "xlm-english",
    "xlm-pooled",
    "xlm-compare",
    "active",
    "stress",
    "onnx",
    "registry",
    "benchmark",
    "analytics",
    "notebook",
    "evaluate",
    "export-final",
    "verify-report",
    "compare-replay",
)


def identity() -> dict[str, Any]:
    hardware = {}
    for device, exe in (("cpu", ".venv/bin/python"), ("cuda", ".venv-cuda/bin/python")):
        info = json.loads(
            subprocess.check_output([exe, "-m", "spamshield", "doctor", "--device", device])
        )
        hardware[device] = {
            k: info[k]
            for k in ("torch", "python", "seed", "threads", "device", "machine", "cuda_build")
        }
        if device == "cuda":
            hardware[device].update(
                gpu=info["gpu"], driver=[s.rsplit(",", 1)[0] for s in info["nvidia_smi"]]
            )
        software = subprocess.check_output(
            [
                exe,
                "-c",
                "from spamshield.records import runtime_versions, fingerprint;print(fingerprint(runtime_versions()))",
            ]
        )
        hardware[device]["packages"] = software.decode().strip()
    inputs = [
        "Makefile",
        "deployment/reproduce.py",
        "deployment/compare_replay.py",
        "notebooks/sms.ipynb",
        "results/manifest.json",
        "frontend/public/development.json",
        "frontend/public/test.json",
        *(str(p.relative_to(PROJECT)) for p in (PROJECT / "configs").rglob("*") if p.is_file()),
    ]
    return {
        "hardware": hardware,
        "code": code_hash(PROJECT),
        "inputs": {p: sha(PROJECT / p) for p in inputs},
    }


def check_history(state: dict[str, Any], current: dict[str, Any], base: Path) -> None:
    completed = state["steps"]
    if current != state["identity"] or [s["name"] for s in completed] != list(
        STEPS[: len(completed)]
    ):
        raise ValueError("Reproduction hardware, code, plan or versions changed")
    for step in completed:
        if step["status"] != 0 or not step["evidence"]:
            raise ValueError("Missing completion evidence")
        for path, digest in step["evidence"].items():
            if sha(safe_child(base, path)) != digest:
                raise ValueError("Reproduction evidence changed")


def pending(base: Path, name: str, known: set[str]) -> list[Path]:
    if name not in TRAIN:
        return []
    return [
        p
        for p in (base / "training").glob("*/" + TRAIN[name] + "/latest.json")
        if str(p.relative_to(base)) not in known
    ]


def evidence(base: Path, name: str, known: set[str]) -> dict[str, str]:
    outputs = []
    roots = {
        "data": ["sources", "splits"],
        "classical": ["classical"],
        "tune": ["search"],
        "calibrate": ["calibration"],
        "lengths": ["lengths"],
        "minilm": ["minilm"],
        "active": ["active"],
        "stress": ["stress"],
        "registry": ["inference"],
        "benchmark": ["benchmark"],
        "analytics": ["analytics"],
        "evaluate": ["evaluation"],
    }
    runs = [base / section / t / "run.json" for section in roots.get(name, []) for t in TASKS]
    if name in TRAIN:
        (pointer,) = pending(base, name, known)
        outputs.append(pointer)
        runs.append(pointer.parent / "run.json")
    extra = {
        "xlm-compare": ["multilingual"],
        "notebook": ["sms_notebook/local"],
        "roberta": ["encoder_comparison/sms"],
        "distill": ["distillation_comparison/sms/research"],
        "onnx": [f"onnx/sms/{source}" for source in ("student", "distilled", "selected")],
    }
    runs.extend(base / location / "run.json" for location in extra.get(name, []))
    for file in runs:
        run = Run.model_validate_json(file.read_bytes())
        outputs.extend([file, base / "index" / run.key / "receipt.json"])
        if run.stage != "registry":
            reports = list((base / "reports" / run.key).glob("*.json"))
            if not reports:
                raise ValueError(f"Missing tracked {name} report")
            outputs.extend(reports)
    if name == "analytics":
        outputs.append(base / "replay/development.json")
    if name == "compare-replay":
        outputs.append(base / "replay/comparison.json")
    return {str(p.relative_to(base)): sha(p) for p in outputs}


def execute(base: Path, state_path: Path, state: dict[str, Any], stop: str | None) -> None:
    known = {path for step in state["steps"] for path in step["evidence"]}
    for name in STEPS[len(state["steps"]) :]:
        args = [
            "make",
            "--no-print-directory",
            name,
            "REPEAT=1",
            "RESUME=1" if pending(base, name, known) else "RESUME=",
        ]
        state["active"] = name
        atomic(state_path, canonical(state))
        print("Starting", name, flush=True)
        started = time.monotonic()
        log = state_path.parent / f"{name}-{time.time_ns()}.log"
        with log.open("xb") as stream:
            result = subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, check=False)
        elapsed = time.monotonic() - started
        if result.returncode:
            raise RuntimeError(
                f"{name} exited with {result.returncode}. Inspect private log {log.name}"
            )
        outputs = evidence(base, name, known)
        outputs[str(log.relative_to(base))] = sha(log)
        state["steps"].append(
            {"name": name, "status": result.returncode, "seconds": elapsed, "evidence": outputs}
        )
        known.update(outputs)
        state["active"] = None
        atomic(state_path, canonical(state))
        print(f"Verified {name} ({elapsed:.1f} s)", flush=True)
        if name == stop:
            print("Stopped at a verified boundary. Continue with RESUME=1.", flush=True)
            return
    check_history(state, identity(), base)
    print("All steps verified", fingerprint(state), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fresh", action="store_true")
    mode.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", choices=STEPS[:-1])
    args = parser.parse_args()
    os.umask(0o077)
    base = storage()
    validate_store(base)
    path = base / "replay/state.json"
    fd = os.open(base, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = identity()
        if args.fresh:
            if any(base.iterdir()):
                raise ValueError("Fresh mode requires an empty private SPAMSHIELD_STORE")
            state: dict[str, Any] = {"identity": current, "steps": [], "active": None}
        else:
            state = json.loads(path.read_bytes())
            check_history(state, current, base)
        execute(base, path, state, args.stop_after)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
