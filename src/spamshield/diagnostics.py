"""Execute a small differentiable operation on the requested device."""

import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

import torch

from .settings import Device, Execution, check_installation


def select_device(profile: Device, index: int) -> torch.device:
    if profile == "cpu":
        return torch.device("cpu")
    if profile != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. GPU work stopped.")
    if not 0 <= index < torch.cuda.device_count():
        raise RuntimeError("Requested CUDA device is not visible")
    return torch.device("cuda", index)


def driver_inventory() -> list[str]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=12,
        check=True,
    )
    lines = result.stdout.strip().splitlines()
    if not lines:
        raise RuntimeError("NVIDIA returned no devices")
    return lines


def host() -> dict[str, object]:
    memory = {
        line.split(":")[0]: int(line.split()[1]) // 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith(("MemTotal:", "MemAvailable:"))
    }
    return {
        "os": platform.system(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "ram_total_mib": memory["MemTotal"],
        "ram_free_mib": memory["MemAvailable"],
        "disk_free_mib": shutil.disk_usage(Path.cwd()).free // 2**20,
    }


def probe(profile: Device, settings: Execution) -> dict[str, Any]:
    check_installation(profile, torch.version.cuda)
    device = select_device(profile, settings.cuda_index)
    torch.set_num_threads(settings.threads)
    torch.manual_seed(settings.seed)
    report: dict[str, Any] = {
        **host(),
        "device": str(device),
        "torch": str(torch.__version__),
        "cuda_build": torch.version.cuda,
        "threads": settings.threads,
        "seed": settings.seed,
    }
    if device.type == "cuda":
        report["nvidia_smi"] = driver_inventory()
        report["visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
        report["gpu"] = torch.cuda.get_device_name(device)
        free, total = torch.cuda.mem_get_info(device)
        report.update(vram_free_mib=free // 2**20, vram_total_mib=total // 2**20)
    layer = torch.nn.Linear(4, 2, bias=False, device=device)
    x = torch.eye(4, device=device, requires_grad=True)
    logits = layer(x)
    logits.square().mean().backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    for tensor in (x, layer.weight, logits, x.grad, layer.weight.grad):
        if tensor is None or tensor.device != device or not bool(torch.isfinite(tensor).all()):
            raise RuntimeError("Unexpected placement, missing gradients or non-finite result")
    if not torch.allclose(logits, layer.weight.T):
        raise RuntimeError("Matrix multiplication check failed")
    report.update(finite=True, gradients=True, matrix_product=True)
    return report
