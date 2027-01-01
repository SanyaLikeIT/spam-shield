"""Stream the verified inference subset to a fresh local volume, never to the build context."""

import sys
import tarfile
from pathlib import Path

from spamshield.backbones import snapshot, specification
from spamshield.partitions import TASKS
from spamshield.records import safe_child
from spamshield.registry import current
from spamshield.vault import storage


def files() -> list[Path]:
    selected: set[Path] = set()
    for task in TASKS:
        catalog, folder = current(task)
        selected.update((folder.parent / "run.json", folder / "catalog.json"))
        for model in catalog.models:
            for asset in model.files:
                asset.verify(folder)
                selected.add(safe_child(folder, asset.name))
            if model.backbone:
                config = specification(model.backbone)
                if config.revision != model.revision:
                    raise ValueError("Incompatible tokenizer revision")
                weights = model.family == "minilm"
                root = snapshot(model.backbone, weights=weights)
                selected.update(
                    safe_child(root, name)
                    for name in config.files
                    if weights or name != "model.safetensors"
                )
    return sorted(selected)


def export() -> None:
    if sys.stdout.isatty():
        raise SystemExit("Pipe only to a private local model volume.")
    selected = files()
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as archive:
        for path in selected:
            name = path.relative_to(storage()).as_posix()
            if safe_child(storage(), name) != path or not name.startswith(
                ("inference/", "pretrained/")
            ):
                raise ValueError("Unexpected deployment path")
            header = tarfile.TarInfo(name)
            header.size = path.stat().st_size
            header.mode = 0o400
            with path.open("rb") as stream:
                archive.addfile(header, stream)


if __name__ == "__main__":
    export()
