"""Own only the ephemeral synthetic check result."""

import json
import os
import tempfile
from pathlib import Path

from .settings import Execution


def synthetic(settings: Execution) -> bytes:
    import torch

    torch.set_num_threads(settings.threads)
    generator = torch.Generator(device="cpu").manual_seed(settings.seed)
    features = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    labels = torch.tensor([0, 1, 0, 1])
    weight = torch.randn(2, 2, generator=generator).mul_(0.01).requires_grad_()
    before = torch.nn.functional.cross_entropy(features @ weight, labels)
    torch.autograd.backward(before)
    if weight.grad is None or not bool(torch.isfinite(weight.grad).all()):
        raise RuntimeError("Missing or invalid synthetic gradients")
    with torch.no_grad():
        updated = weight - weight.grad
        after = torch.nn.functional.cross_entropy(features @ updated, labels)
        if not bool(after < before) or not torch.equal((features @ updated).argmax(1), labels):
            raise RuntimeError("Synthetic training step failed")
    return (
        json.dumps(
            {
                "kind": "synthetic",
                "format": 1,
                "seed": settings.seed,
                "device": "cpu",
                "check": "passed",
            },
            sort_keys=True,
        )
        + "\n"
    ).encode()


def destination(root: Path) -> Path:
    base = root / ".generated"
    if base.is_symlink() or (base.exists() and not base.is_dir()):
        raise ValueError("Unsafe generated directory")
    path = base / "smoke.json"
    if path.is_symlink():
        raise ValueError("Unsafe output link")
    return path


def owned(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size > 256:
        return False
    try:
        obj = json.loads(path.read_bytes())
    except (ValueError, UnicodeError):
        return False
    return (
        isinstance(obj, dict)
        and type(obj.get("seed")) is int
        and obj
        == {
            "kind": "synthetic",
            "format": 1,
            "seed": obj["seed"],
            "device": "cpu",
            "check": "passed",
        }
    )


def write_result(root: Path, content: bytes) -> None:
    target = destination(root)
    if target.exists() and not owned(target):
        raise ValueError("Unrecognized output. Refusing to replace it.")
    target.parent.mkdir(exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        tmp.write(content)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, target)


def clean_generated(root: Path) -> int:
    path = destination(root)
    if not path.exists():
        return 0
    if not owned(path):
        raise ValueError("Unrecognized output. Refusing to remove it.")
    path.unlink()
    return 1
