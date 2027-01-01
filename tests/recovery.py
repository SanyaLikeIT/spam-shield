"""Opt-in real CUDA interruption and corruption tests using only SMS train/dev."""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from spamshield.backbones import DISTIL, snapshot
from spamshield.checkpoints import Pointer
from spamshield.partitions import split_key
from spamshield.records import sha
from spamshield.vault import PROJECT, storage


def test_cuda_recovery() -> None:
    base = storage()
    with tempfile.TemporaryDirectory(dir=base) as temporary:
        root = Path(temporary)
        path = snapshot(DISTIL)
        shutil.copytree(path, root / "pretrained" / path.name)
        key = split_key("sms")
        shutil.copytree(base / "partitions" / key, root / "partitions" / key)
        env = {
            **os.environ,
            "SPAMSHIELD_STORE": str(root),
            "PYTHONHASHSEED": "42",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
        command = [sys.executable, "-m", "spamshield", "engine", "--profile", "pilot", "--attempt"]

        def complete(*args: str) -> dict[str, Any]:
            out = subprocess.run(
                [*command, *args],
                capture_output=True,
                env=env,
                cwd=PROJECT,
                timeout=300,
                check=True,
            )
            data: dict[str, Any] = json.loads(out.stdout.splitlines()[-1])
            return data

        before = complete("control")
        archive = root / "reports" / before["run"] / (before["record"] + ".json")
        digest = sha(archive)
        with subprocess.Popen(
            [*command, "restart"], stdout=subprocess.PIPE, env=env, cwd=PROJECT
        ) as proc:
            assert proc.stdout
            try:
                for line in proc.stdout:
                    if json.loads(line).get("checkpoint_step") == 2:
                        proc.terminate()
                        break
                assert proc.wait(timeout=15) == -signal.SIGTERM
            finally:
                if proc.poll() is None:
                    proc.kill()
        folder = root / "training" / before["training"] / "restart"
        marker = folder / "latest.json"
        pointer = Pointer.model_validate_json(marker.read_bytes())
        assert not pointer.cursor.finished and pointer.cursor.step == 2
        # Damage a disposable copy, leaving the original recovery point intact.
        damaged = root / "damaged"
        relative = folder.relative_to(root)
        for group in ("partitions", "pretrained"):
            shutil.copytree(root / group, damaged / group)
        target = damaged / relative
        target.mkdir(parents=True)
        shutil.copyfile(marker, target / marker.name)
        (target / (pointer.digest + ".pt")).write_bytes(b"truncated")
        failed = subprocess.run(
            [*command, "restart", "--resume"],
            env={**env, "SPAMSHIELD_STORE": str(damaged)},
            capture_output=True,
            timeout=300,
            cwd=PROJECT,
        )
        assert failed.returncode != 0 and b"Invalid checkpoint digest" in failed.stderr
        assert sha(folder / (pointer.digest + ".pt")) == pointer.digest
        after = complete("restart", "--resume")
        assert after["best"] == before["best"] and after["curve"] == before["curve"]
        assert after["run"] == before["run"] and after["record"] != before["record"]
        assert sha(archive) == digest
        end = Pointer.model_validate_json(marker.read_bytes())
        assert end.cursor.finished and end.cursor.step == 8
        print("CUDA recovery at step 2 matched control through step 8", after["best"])
