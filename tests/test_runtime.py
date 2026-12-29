import json
from pathlib import Path

import pytest
import torch

from spamshield.cli import main
from spamshield.diagnostics import probe, select_device
from spamshield.local import clean_generated, synthetic, write_result
from spamshield.settings import Execution, check_versions, configuration

RUNTIME = Execution(42, 2, 0)


def test_cpu_doctor_executes_backward() -> None:
    report = probe("cpu", RUNTIME)
    assert report["device"] == "cpu"
    assert report["finite"] and report["gradients"] and report["matrix_product"]
    assert report["ram_total_mib"] >= report["ram_free_mib"] > 0
    assert report["disk_free_mib"] > 0


def test_missing_gpu_does_not_run_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="unavailable"):
        select_device("cuda", 0)
    assert main(["doctor", "--device", "cuda"]) == 1


def test_unknown_gpu_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(RuntimeError, match="not visible"):
        select_device("cuda", 1)


@pytest.mark.parametrize(
    ("version", "build"), [("2.8.0+cpu", None), ("2.7.0", "12.8"), ("2.8.0", "11.8")]
)
def test_incompatible_cuda(version: str, build: str | None) -> None:
    with pytest.raises(RuntimeError):
        check_versions("cuda", (3, 11), version, build)


def test_incompatible_python() -> None:
    with pytest.raises(RuntimeError, match="Python"):
        check_versions("cpu", (3, 10), "2.8.0+cpu", None)
    with pytest.raises(RuntimeError, match="CPU"):
        check_versions("cpu", (3, 11), "2.8.0", "12.8")


@pytest.mark.parametrize("value", ["true", "-1", "1", "8", "3.5"])
def test_invalid_threads(tmp_path: Path, value: str) -> None:
    config = tmp_path / "test.toml"
    config.write_text(f"[execution]\nthreads={value}\nseed=42\ncuda_index=0\n")
    with pytest.raises(ValueError):
        configuration(config)
    assert main(["--config", str(config), "smoke"]) == 1
    assert not (tmp_path / ".generated").exists()


def test_smoke_is_repeatable_and_local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = Path("configs/runtime.toml").resolve()
    assert configuration(config) == RUNTIME
    monkeypatch.chdir(tmp_path)
    for _ in range(2):
        assert main(["--config", str(config), "smoke"]) == 0
        data = (tmp_path / ".generated/smoke.json").read_bytes()
        assert data == synthetic(RUNTIME)
        assert json.loads(data)["kind"] == "synthetic"
    keep = tmp_path / ".generated/keep.json"
    keep.write_text("owner file")
    assert clean_generated(tmp_path) == 1
    assert clean_generated(tmp_path) == 0
    assert keep.read_text() == "owner file"


@pytest.mark.parametrize("mode", ["foreign", "directory", "link", "parent-link"])
def test_safe_cleanup(tmp_path: Path, mode: str) -> None:
    output = tmp_path / ".generated"
    other = tmp_path / "private"
    other.mkdir()
    original = other / "smoke.json"
    original.write_text("unrelated")
    if mode == "parent-link":
        output.symlink_to(other, target_is_directory=True)
    else:
        output.mkdir()
        target = output / "smoke.json"
        if mode == "foreign":
            target.write_text("unrelated")
        elif mode == "directory":
            target.mkdir()
        else:
            target.symlink_to(original)
    with pytest.raises(ValueError):
        clean_generated(tmp_path)
    with pytest.raises(ValueError):
        write_result(tmp_path, b"replacement")
    assert original.read_text() == "unrelated"


def test_cli_requires_explicit_device() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["doctor"])
    assert exc.value.code == 2
