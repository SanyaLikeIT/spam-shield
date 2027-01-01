"""Verify the private SMS notebook output against local data and CUDA inference."""

import hashlib
import json
import math
import resource
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import Field, PositiveFloat, PositiveInt

from .backbones import BERT, DISTIL, specification, tokenizer
from .batches import LENGTHS, encode, inner_split
from .calibration import binary_scores
from .classic import language_ap
from .diagnostics import probe, select_device
from .engine import Plan, predict
from .partitions import load_partition, serialize, split_key
from .records import (
    Digest,
    Record,
    Report,
    Run,
    code_hash,
    runtime_versions,
    safe_child,
    save,
    sha,
)
from .settings import Execution
from .tracking import log_report
from .transformer import compatible, load_classifier
from .vault import PROJECT, Kind, publish, storage, validate_store

REVISION = "52f12518afbea969d766491a2b3dea8b7b8b35d2"
SOURCES = "8ced241c93dfabb19a5afc7df9dadf5054bf3d1e9eb016a15aeba46c80b04d13"
CODE = "f4ba283ad8740ed95763577685af8434a9fea574fcd20355f025f0ecbb4190d5"
STAGES = ("teacher", "student", "distilled")
AP_TOLERANCE = 0.001


class Result(Record):
    report: Report
    weights: Digest
    run_id: Digest


class GPUProbe(Record):
    os: Literal["Linux"]
    machine: Literal["x86_64"]
    python: str = Field(pattern=r"^3\.11\.\d+$")
    device: Literal["cuda:0"]
    torch: Literal["2.8.0+cu128"]
    cuda_build: Literal["12.8"]
    gpu: str = Field(min_length=1, max_length=128)
    nvidia_smi: list[str] = Field(min_length=1)
    visible_devices: str
    threads: Literal[2]
    seed: Literal[42]
    finite: Literal[True]
    gradients: Literal[True]
    matrix_product: Literal[True]
    ram_total_mib: PositiveInt
    ram_free_mib: PositiveInt
    vram_total_mib: PositiveInt
    vram_free_mib: PositiveInt
    disk_free_mib: PositiveInt


Origin = Literal["local", "kaggle"]


class Evidence(Record):
    origin: Origin
    revision: str
    sources: Digest
    lock: Digest
    device: GPUProbe
    recovered_step: Literal[100]
    recovered_key: Digest
    checkpoint: Digest
    models: dict[str, Result]
    seconds: PositiveFloat


def read_evidence(folder: Path, expected: str, *, origin: Origin) -> Evidence:
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Expected an isolated output directory")
    names = {"sms.json", *(s + ".safetensors" for s in STAGES)}
    if {p.name for p in folder.iterdir()} != names:
        raise ValueError("Unexpected notebook outputs")
    path = safe_child(folder, "sms.json")
    if path.stat().st_size > 1024 * 1024 or sha(path) != expected:
        raise ValueError("Wrong manifest digest")
    evidence = Evidence.model_validate_json(path.read_bytes())
    if evidence.origin != origin:
        raise ValueError("Notebook environment mismatch")
    if (
        evidence.revision != REVISION
        or evidence.sources != SOURCES
        or evidence.lock != sha(PROJECT / "uv.lock")
        or set(evidence.models) != set(STAGES)
    ):
        raise ValueError("Incompatible notebook source or device")
    return evidence


def verify_runs(folder: Path, evidence: Evidence, settings: Execution) -> None:
    rows = inner_split(load_partition("sms", "train", "research"), settings.seed, pilot=False)
    hashes = {
        k: hashlib.sha256(serialize(part)).hexdigest()
        for k, part in (
            ("training", rows.train),
            ("validation", rows.validation),
            ("calibration", rows.calibration),
        )
    }
    versions = runtime_versions()
    for stage in STAGES:
        model = evidence.models[stage]
        report, run = model.report, model.report.run
        name = compatible(run, "sms", stage)
        plan = Plan(
            name=name, profile="research", epochs=3 if name == BERT else 2, paired=name == DISTIL
        )
        path = safe_child(folder, stage + ".safetensors")
        steps = math.ceil(len(rows.train) / plan.effective)
        updates = report.metrics.get("updates")
        ap = report.metrics.get("dev_ap.en")
        c = run.configuration
        if (
            run.key != model.run_id
            or run.mode != "research"
            or run.seed != settings.seed
            or run.source_code != CODE
            or report.device != "cuda:0"
            or report.failures
            or not report.peak_vram_mib
            or not report.wall_seconds
            or any(run.inputs.get(k) != value for k, value in hashes.items())
            or any(
                run.software.get(k) != versions[k]
                for k in (
                    "torch",
                    "transformers",
                    "tokenizers",
                    "numpy",
                    "scikit-learn",
                    "safetensors",
                )
            )
            or c.get("gpu") != evidence.device.gpu
            or c.get("cuda") != evidence.device.cuda_build
            or c.get("plan") != plan.model_dump()
            or c.get("actual_microbatch") not in (1, 2)
            or c.get("tokens") != LENGTHS["sms"]
            or c.get("inference_batch") != 16
            or c.get("effective_batch") != plan.effective
            or updates not in ({2 * steps, 3 * steps} if name == BERT else {2 * steps})
            or ap is None
            or not 0 <= ap <= 1
            or path.stat().st_size != report.metrics.get("weight_bytes")
            or sha(path) != model.weights
        ):
            raise ValueError(f"Incompatible {stage} report or weights")
    teacher, student, distilled = (evidence.models[k] for k in STAGES)
    kd = distilled.report.run
    if (
        student.report.run.configuration.get("training_key") != evidence.recovered_key
        or kd.inputs.get("teacher") != teacher.run_id
        or kd.inputs.get("student") != student.run_id
        or kd.inputs.get("teacher_weights") != teacher.weights
        or kd.model_revisions.get(BERT) != specification(BERT).revision
        or kd.configuration.get("loss") != "CE+KL"
        or kd.configuration.get("alpha") != 0.5
        or kd.configuration.get("temperature") != 2.0
        or kd.configuration["actual_microbatch"]
        != student.report.run.configuration["actual_microbatch"]
        or not {"design", "initial", "logits"} <= kd.inputs.keys()
    ):
        raise ValueError("Inconsistent recovery or distillation provenance")


def verify(
    folder: Path, digest: str, settings: Execution, *, origin: Origin = "local"
) -> dict[str, Any]:
    start = time.monotonic()
    evidence = read_evidence(folder, digest, origin=origin)
    verify_runs(folder, evidence, settings)
    host = probe("cuda", settings)
    device = select_device("cuda", settings.cuda_index)
    torch.cuda.reset_peak_memory_stats(device)
    dev = load_partition("sms", "dev", "research")
    files: dict[str, tuple[Path, Kind]] = {"sms.json": (folder / "sms.json", "report")}
    metrics: dict[str, float | None] = {"notebook_seconds": evidence.seconds}
    for stage in STAGES:
        result = evidence.models[stage]
        name = compatible(result.report.run, "sms", stage)
        filename = stage + ".safetensors"
        weights = safe_child(folder, filename)
        model = load_classifier(name, weights, result.weights, device)
        tok = tokenizer(name)
        logits = predict(model, encode(tok, dev, LENGTHS["sms"]), tok.pad_token_id, device, 16)
        ap = language_ap(dev, binary_scores(logits.double().numpy()))["en"]
        expected = result.report.metrics["dev_ap.en"]
        if expected is None or not math.isclose(ap, expected, abs_tol=AP_TOLERANCE):
            raise ValueError(f"Local CUDA dev AP mismatch for {stage}")
        metrics[stage + "_dev_ap"] = ap
        metrics[stage + "_ap_delta"] = ap - expected
        files[filename] = (weights, "model")
        del model
    summary: dict[str, Any] = {
        "origin": evidence.origin,
        "gpu": evidence.device.gpu,
        "metrics": metrics,
    }
    run = Run(
        task="sms",
        stage="sms_notebook",
        mode="research",
        seed=settings.seed,
        source_code=code_hash(PROJECT),
        software=runtime_versions(),
        configuration={
            "gpu": host["gpu"],
            "origin": origin,
            "training_gpu": evidence.device.gpu,
            "tolerance": AP_TOLERANCE,
        },
        inputs={
            "manifest": digest,
            "notebook": sha(PROJECT / "notebooks/sms.ipynb"),
            **{k: v.run_id for k, v in evidence.models.items()},
        },
        split=split_key("sms"),
        model_revisions=evidence.models["distilled"].report.run.model_revisions,
    )
    base = storage()
    publish(base, run, files)
    report = Report(
        run=run,
        device=str(device),
        wall_seconds=time.monotonic() - start,
        peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_vram_mib=torch.cuda.max_memory_allocated(device) / 2**20,
        parameters=run.configuration,
        metrics=metrics,
        intervals={},
        failures=[],
    )
    record = log_report(base, report)
    save(base / "reports" / run.key / f"{record}.json", report)
    save(base / "sms_notebook" / origin / "run.json", run)
    return {**summary, "run": run.key, "record": record}


def execute(settings: Execution) -> dict[str, Any]:
    """Run the repository notebook in a new private directory with a separate interpreter."""
    base = storage()
    validate_store(base)
    probe("cuda", settings)
    doc = json.loads((PROJECT / "notebooks/sms.ipynb").read_bytes())
    cells = [c for c in doc["cells"] if c["cell_type"] == "code"]
    if not cells or any(c["outputs"] or c["execution_count"] is not None for c in cells):
        raise ValueError("Expected a clean notebook")
    program = "\n\n".join("".join(c["source"]) for c in cells)
    with tempfile.TemporaryDirectory(dir=base, prefix="sms-notebook-") as directory:
        folder = Path(directory)
        process = subprocess.run(
            [str(PROJECT / ".tooling/bin/python"), "-I", "-u", "-c", program],
            cwd=folder,
            capture_output=True,
            text=True,
            timeout=5400,
        )
        if process.returncode:
            raise RuntimeError(f"SMS notebook failed (exit {process.returncode})")
        (digest,) = [
            line.split()[1]
            for line in process.stdout.splitlines()
            if line.startswith("SMS_MANIFEST_SHA256 ")
        ]
        return verify(folder, digest, settings)
