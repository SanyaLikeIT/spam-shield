"""A private DVC store with independent SHA-256 verification before and after transfer."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Literal

from spamshield.records import Artifact, Receipt, Run, atomic, safe_child, save, sha

Kind = Literal["source", "model", "report", "configuration", "fixture", "dataset"]
PROJECT = Path(__file__).resolve().parents[2]


def storage() -> Path:
    return Path(
        os.environ.get("SPAMSHIELD_STORE", str(Path.home() / ".local/share/spamshield"))
    ).resolve()


def validate_store(base: Path) -> None:
    if base.resolve().is_relative_to(PROJECT) or any(
        (p / ".git").exists() for p in [base, *base.parents]
    ):
        raise ValueError("Choose a private store outside Git")
    base.mkdir(mode=0o700, parents=True, exist_ok=True)


def dvc(work: Path, *args: str) -> None:
    env = {
        **os.environ,
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
        "DVC_NO_ANALYTICS": "1",
        "DO_NOT_TRACK": "1",
        "DVC_NO_UPDATE": "1",
    }
    result = subprocess.run(
        [str(Path(sys.executable).with_name("dvc")), *args],
        cwd=work,
        capture_output=True,
        env=env,
        timeout=600,
    )
    if result.returncode:
        raise RuntimeError(f"Local DVC {args[0]} failed (exit {result.returncode})")


def initialize(work: Path, base: Path) -> None:
    validate_store(base)
    if work.is_symlink() or work.exists() and any(work.iterdir()):
        raise ValueError("Empty DVC workspace required")
    work.mkdir(parents=True, mode=0o700, exist_ok=True)
    dvc(work, "init", "--no-scm", "--quiet")
    dvc(work, "remote", "add", "--local", "-d", "private", str(base / "objects"))


def attest(work: Path) -> None:
    run = Run.model_validate_json((work / "run.json").read_bytes())
    payload = work / "payload"
    manifest = Receipt.model_validate_json((work / "expected.json").read_bytes())
    if manifest.key != run.key:
        raise ValueError("Unexpected run identity")
    manifest.verify(payload)
    save(work / "receipt.json", manifest)


def publish(base: Path, run: Run, files: dict[str, tuple[Path, Kind]]) -> Receipt:
    validate_store(base)
    target = base / "index" / run.key
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        work = Path(tmp)
        payload = work / "payload"
        items = []
        for name, (source, kind) in sorted(files.items()):
            if source.is_symlink() or not source.is_file():
                raise ValueError("Invalid artifact input")
            items.append(
                Artifact(
                    name=name,
                    kind=kind,
                    sha256=sha(source),
                    size=source.stat().st_size,
                    revision="1",
                )
            )
            safe_child(payload, name)
        expected = Receipt(key=run.key, artifacts=items)
        if target.exists():
            if expected != Receipt.model_validate_json((target / "receipt.json").read_bytes()):
                raise ValueError("Immutable run has different artifacts")
            restore(base, run, expected, work)
            return expected
        initialize(work, base)
        for obj in items:
            destination = safe_child(payload, obj.name)
            destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            shutil.copyfile(files[obj.name][0], destination)
        save(work / "run.json", run)
        save(work / "expected.json", expected)
        shutil.copyfile(PROJECT / "pipelines/dvc.yaml", work / "dvc.yaml")
        dvc(work, "add", "payload")
        dvc(work, "repro")
        receipt = Receipt.model_validate_json((work / "receipt.json").read_bytes())
        if receipt != expected:
            raise ValueError("Pipeline receipt mismatch")
        dvc(work, "push", "-j", "2")
        index = work / "index"
        index.mkdir()
        for filename in (
            "payload.dvc",
            "run.json",
            "expected.json",
            "receipt.json",
            "dvc.lock",
            "dvc.yaml",
        ):
            shutil.copyfile(work / filename, index / filename)
        target.parent.mkdir(exist_ok=True, mode=0o700)
        index.rename(target)
    return receipt


def restore(base: Path, run: Run, receipt: Receipt, work: Path) -> Path:
    if run.key != receipt.key:
        raise ValueError("Incompatible run")
    index = base / "index" / run.key
    if (
        Run.model_validate_json((index / "run.json").read_bytes()) != run
        or Receipt.model_validate_json((index / "receipt.json").read_bytes()) != receipt
    ):
        raise ValueError("Index mismatch")
    initialize(work, base)
    pointer = (index / "payload.dvc").read_bytes()
    import yaml

    spec = yaml.safe_load(pointer)
    if (
        not isinstance(spec, dict)
        or list(spec) != ["outs"]
        or len(spec["outs"]) != 1
        or spec["outs"][0].get("path") != "payload"
    ):
        raise ValueError("Invalid payload pointer")
    atomic(work / "payload.dvc", pointer)
    dvc(work, "pull", "-j", "2", "payload.dvc")
    receipt.verify(work / "payload")
    return work / "payload"


if __name__ == "__main__":
    attest(Path.cwd())
