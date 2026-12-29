"""Validation for the local runtime and explicit compute profiles."""

import sys
import tomllib
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Literal

Device = Literal["cpu", "cuda"]


@dataclass(frozen=True)
class Execution:
    seed: int
    threads: int
    cuda_index: int

    def __post_init__(self) -> None:
        if any(type(x) is not int for x in (self.seed, self.threads, self.cuda_index)):
            raise ValueError("Execution settings must be integers")
        if not (0 <= self.seed < 2**32 and 2 <= self.threads <= 4 and self.cuda_index >= 0):
            raise ValueError("Invalid seed, thread budget or GPU index")


def configuration(path: Path) -> Execution:
    with path.open("rb") as stream:
        table = tomllib.load(stream)
    if set(table) != {"execution"} or not isinstance(table["execution"], dict):
        raise ValueError("Missing or unknown configuration section")
    settings = table["execution"]
    if set(settings) != {"seed", "threads", "cuda_index"}:
        raise ValueError("Unexpected execution keys")
    return Execution(**settings)


def check_versions(
    device: Device, python: tuple[int, int], torch_version: str, cuda: str | None
) -> None:
    if python != (3, 11):
        raise RuntimeError("Run setup with Python 3.11")
    if device == "cpu":
        if torch_version != "2.8.0+cpu" or cuda is not None:
            raise RuntimeError("Expected the locked CPU build")
    elif device == "cuda":
        if torch_version not in {"2.8.0", "2.8.0+cu128"} or cuda != "12.8":
            raise RuntimeError("Expected the locked CUDA 12.8 build")
    else:
        raise ValueError("Unknown compute profile")


def check_installation(device: Device, cuda: str | None) -> None:
    check_versions(device, (sys.version_info.major, sys.version_info.minor), version("torch"), cuda)
