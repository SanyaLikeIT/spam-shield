"""Private, atomic restart points at optimizer step boundaries."""

import os
import random
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import Field
from safetensors.torch import save_file

from .records import Digest, Record, Run, safe_child, save, sha


class Cursor(Record):
    epoch: int = Field(ge=0)
    offset: int = Field(ge=0)
    step: int = Field(ge=0)
    microbatch: int = Field(ge=1)
    best: Digest | None = None
    design_sha: Digest | None = None
    curve: list[dict[str, float]] = []
    loss_sum: float = 0.0
    seconds: float = Field(default=0.0, ge=0)
    failures: list[str] = []
    finished: bool = False


class Pointer(Record):
    key: Digest
    digest: Digest
    cursor: Cursor


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def randomness(device: torch.device) -> dict[str, Any]:
    numpy_state = np.random.get_state(legacy=True)
    if not isinstance(numpy_state, tuple):
        raise ValueError("Unexpected NumPy RNG format")
    algo, keys, pos, gaussian, value = numpy_state
    return {
        "python": random.getstate(),
        "numpy": (algo, keys.tolist(), pos, gaussian, value),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def reset_randomness(state: dict[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    algo, keys, pos, gaussian, value = state["numpy"]
    np.random.set_state((algo, np.asarray(keys, dtype=np.uint32), pos, gaussian, value))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def store_file(folder: Path, suffix: str, writer: Callable[[Path], None]) -> str:
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = Path(temp) / "payload"
        writer(path)
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
        digest = sha(path)
        os.replace(path, folder / (digest + suffix))
    return digest


def best_weights(folder: Path, model: torch.nn.Module) -> str:
    return store_file(folder, ".safetensors", lambda path: save_file(model.state_dict(), str(path)))


def verified(folder: Path, digest: str, suffix: str) -> Path:
    path = safe_child(folder, digest + suffix)
    if not path.is_file() or sha(path) != digest:
        raise ValueError("Invalid checkpoint digest")
    return path


def checkpoint(folder: Path, run: Run, cursor: Cursor, state: dict[str, Any]) -> None:
    target = folder / "latest.json"
    previous = Pointer.model_validate_json(target.read_bytes()) if target.exists() else None
    if previous and previous.key != run.key:
        raise ValueError("Cannot replace a different run")
    payload = {"run": run.model_dump(mode="json"), "cursor": cursor.model_dump(), "state": state}
    digest = store_file(folder, ".pt", lambda path: torch.save(payload, path))
    save(target, Pointer(key=run.key, digest=digest, cursor=cursor))
    if previous and previous.digest != digest:
        (folder / (previous.digest + ".pt")).unlink(missing_ok=True)


def restore_step(folder: Path, run: Run) -> tuple[Cursor, dict[str, Any]]:
    ref = Pointer.model_validate_json(safe_child(folder, "latest.json").read_bytes())
    if ref.key != run.key:
        raise ValueError("Changed inputs or configuration")
    if ref.cursor.best is not None:
        verified(folder, ref.cursor.best, ".safetensors")
    path = verified(folder, ref.digest, ".pt")
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (
        Run.model_validate(payload["run"]) != run
        or Cursor.model_validate(payload["cursor"]) != ref.cursor
    ):
        raise ValueError("Incompatible checkpoint metadata")
    return ref.cursor, dict(payload["state"])
