"""Offline checks for notebook boundaries. Real execution has a separate CUDA gate."""

import ast
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from spamshield.notebook import REVISION, SOURCES, STAGES, GPUProbe, read_evidence
from spamshield.partitions import Snapshot, split_key
from spamshield.records import sha
from spamshield.vault import PROJECT


def test_notebook_is_clean_and_binds_the_sms_split() -> None:
    document = json.loads((PROJECT / "notebooks/sms.ipynb").read_bytes())
    assert document["nbformat"] == 4
    code = []
    for cell in document["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
            source = "".join(cell["source"])
            compile(source, "sms.ipynb", "exec")
            code.append(source)
    program = "\n".join(code)
    assert REVISION in program and SOURCES in program
    assert "KAGGLE_API_TOKEN" not in program and "kaggle.json" not in program
    (snapshot,) = [
        ast.literal_eval(stmt.value)
        for stmt in ast.parse(program).body
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == "manifest"
    ]
    assert Snapshot.model_validate(snapshot).key == split_key("sms")


def test_reject_unsafe_unverified_or_incomplete_notebook_files(tmp_path: Path) -> None:
    path = tmp_path / "sms.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="Unexpected notebook outputs"):
        read_evidence(tmp_path, sha(path), origin="local")
    for name in STAGES:
        (tmp_path / (name + ".safetensors")).touch()
    with pytest.raises(ValueError, match="Wrong manifest digest"):
        read_evidence(tmp_path, "0" * 64, origin="local")
    with pytest.raises(ValidationError):
        read_evidence(tmp_path, sha(path), origin="local")
    original = tmp_path / "original.json"
    path.rename(original)
    path.symlink_to(original)
    with pytest.raises(ValueError, match="Unexpected notebook outputs"):
        read_evidence(tmp_path, sha(original), origin="local")
    original.unlink()
    with pytest.raises(ValueError, match="links are unsupported"):
        read_evidence(tmp_path, "0" * 64, origin="local")


@pytest.fixture
def device() -> dict[str, object]:
    return {
        "os": "Linux",
        "machine": "x86_64",
        "python": "3.11.0",
        "device": "cuda:0",
        "torch": "2.8.0+cu128",
        "cuda_build": "12.8",
        "gpu": "fixture",
        "nvidia_smi": ["fixture"],
        "visible_devices": "0",
        "threads": 2,
        "seed": 42,
        "finite": True,
        "gradients": True,
        "matrix_product": True,
        "ram_total_mib": 2,
        "ram_free_mib": 1,
        "vram_total_mib": 2,
        "vram_free_mib": 1,
        "disk_free_mib": 1,
    }


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("device", "cpu"),
        ("finite", False),
        ("gradients", False),
        ("matrix_product", False),
        ("nvidia_smi", []),
        ("cuda_build", None),
    ],
)
def test_incompatible_device_evidence_is_rejected(
    device: dict[str, object], field: str, bad: object
) -> None:
    GPUProbe.model_validate(device)
    with pytest.raises(ValidationError):
        GPUProbe.model_validate({**device, field: bad})


def test_local_evidence_cannot_be_submitted_as_hosted(
    tmp_path: Path, device: dict[str, object]
) -> None:
    for stage in STAGES:
        (tmp_path / f"{stage}.safetensors").touch()
    manifest = tmp_path / "sms.json"
    manifest.write_text(
        json.dumps(
            {
                "origin": "local",
                "revision": REVISION,
                "sources": SOURCES,
                "lock": sha(PROJECT / "uv.lock"),
                "device": device,
                "recovered_step": 100,
                "recovered_key": "0" * 64,
                "checkpoint": "1" * 64,
                "models": {},
                "seconds": 1.0,
            }
        )
    )
    with pytest.raises(ValueError, match="environment mismatch"):
        read_evidence(tmp_path, sha(manifest), origin="kaggle")
    with pytest.raises(ValueError, match="Incompatible notebook"):
        read_evidence(tmp_path, sha(manifest), origin="local")


def test_notebook_defaults_to_local_and_does_not_log_untrusted_metadata(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from spamshield.cli import main

    path = tmp_path / "sms.json"
    path.write_text('{"origin":"sensitive test marker"}')
    for stage in STAGES:
        (tmp_path / f"{stage}.safetensors").touch()
    assert main(["verify-notebook", "--folder", str(tmp_path), "--sha256", sha(path)]) == 1
    error = capsys.readouterr().err
    assert "verification failed" in error and "sensitive test marker" not in error
