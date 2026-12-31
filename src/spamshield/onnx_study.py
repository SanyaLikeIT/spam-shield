"""Export the tuned SMS model and both paired students to local DVC bundles."""

import gc
import json
import resource
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnx
import onnxruntime as ort  # type: ignore[import-untyped]
import torch

from .backbones import DISTIL, snapshot, specification
from .batches import encode
from .calibrated import Calibrated, research_files
from .calibration import Values, binary_scores
from .contrast import dev_scores
from .diagnostics import probe, select_device
from .engine import predict
from .onnx_graphs import neural_graph, quantize, sparse_graph
from .parity import LIMITS, Limits, compare, tolerances
from .partitions import Example, load_partition, split_key
from .portable import MODES, SPARSE, TOKENS, Manifest, Portable, Precision, check_profile
from .records import (
    Report,
    Run,
    atomic,
    canonical,
    code_hash,
    fingerprint,
    runtime_versions,
    save,
    sha,
)
from .settings import Device, Execution
from .tracking import log_report
from .transformer import Transformer
from .vault import PROJECT, Kind, publish, storage

Source = Literal["selected", "student", "distilled"]
SOURCES: tuple[Source, ...] = ("selected", "student", "distilled")
BATCH = 16


def probes() -> list[Example]:
    texts = [
        "☃",
        "Meet at noon.",
        "Cafe\u0301, mañana. 你好 🌤️",
        "one " * 126,
        "two " * 127,
        "note " * 1100,
    ]
    return [
        Example(uid=fingerprint(i), group=fingerprint(i), language="en", label=0, text=t)
        for i, t in enumerate(texts)
    ]


def linear_logits(margins: Values) -> Values:
    return np.column_stack((np.zeros_like(margins), margins))


def raw(model: Transformer, rows: list[Example]) -> Values:
    tokens = encode(model.tok, rows, model.limit)
    scores = predict(model.model, tokens, model.tok.pad_token_id, model.device, model.batch)
    return np.asarray(scores.double().numpy(), dtype=np.float64)


def build(
    source: Source,
    work: Path,
    folder: Path,
    dev: list[Example],
    settings: Execution,
    device: torch.device,
    inputs: dict[str, str],
) -> tuple[Manifest, Values, Values]:
    folder.mkdir()
    if source == "selected":
        linear, order, margins = Calibrated.load("sms", settings.seed, source, work)
        if order != inputs["dev_order"]:
            raise ValueError("Wrong dev order")
        inputs.update(linear.inputs)
        inputs["trained"] = linear.inputs["search"]
        bundle = linear.bundle
        limit = bundle.options.max_chars
        calibration, policies = linear.calibration, linear.policies
        reference = linear_logits(bundle.score([r.text for r in dev]))
        fixture = linear_logits(bundle.score([r.text for r in probes()]))
        save(folder / "vectorizer.json", bundle)
        sparse_graph(bundle, folder / "linear.onnx")
    else:
        run, receipt, payload = research_files(
            "sms", source, settings.seed, work / source, neural=True
        )
        inputs.update(trained=run.key, receipt=fingerprint(receipt.model_dump()))
        margins, _ = dev_scores(payload, dev)
        model = Transformer.load(run, receipt, payload, device)
        calibration, policies = model.calibration, model.policies
        limit = model.limit
        reference = raw(model, dev)
        fixture = raw(model, probes())
        origin = snapshot(DISTIL, weights=False)
        (folder / "tokenizer").mkdir()
        for name in specification(DISTIL).files:
            if name != "model.safetensors":
                shutil.copyfile(origin / name, folder / "tokenizer" / name)
        neural_graph(model.model, folder / "fp32.onnx", device)
        neural_graph(model.model.half(), folder / "fp16.onnx", device)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        quantize(folder / "fp32.onnx", folder / "int8.onnx")
    np.testing.assert_allclose(binary_scores(reference), margins, atol=2e-5, rtol=2e-5)
    meta = Manifest(
        task="sms",
        source=source,
        trained=inputs["trained"],
        split=split_key("sms"),
        labels=["ham", "spam"],
        calibration=calibration,
        policies=policies,
        limit=limit,
        inputs=SPARSE if source == "selected" else TOKENS,
        versions={
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "torch": str(torch.__version__),
            "opset": "17",
            "preprocessing": sha(PROJECT / "src/spamshield/linear.py")
            if source == "selected"
            else specification(DISTIL).revision,
        },
        assets={p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob("*") if p.is_file()},
    )
    save(folder / "bundle.json", meta)
    return meta, reference, fixture


def benchmark(
    folder: Path,
    meta: Manifest,
    precision: Precision,
    device: Device,
    settings: Execution,
    dev: list[Example],
    reference: Values,
    fixture: Values,
    limits: Limits,
) -> dict[str, Any]:
    model = Portable(
        folder,
        meta,
        precision,
        device,
        settings.cuda_index,
        settings.threads,
        folder.parent / "nodes",
    )
    texts = [r.text for r in probes()]
    mixed = model.logits(texts)
    profile = check_profile(Path(model.runtime.end_profiling()), device, model.linear)
    singles = np.vstack([model.logits([t]) for t in texts])
    if not model.linear:
        native = encode(model.adapter, probes(), meta.limit)
        assert len(native[-1]) == len(native[-2]) == len(native[-3]) == meta.limit
        feeds = model.inputs(texts)
        for i, ids in enumerate(native):
            mask = feeds["attention_mask"][i].astype(bool)
            if feeds["input_ids"][i, mask].tolist() != ids:
                raise ValueError("Preprocessing parity failure")
    scores = np.vstack(
        [model.logits([r.text for r in dev[i : i + BATCH]]) for i in range(0, len(dev), BATCH)]
    )
    report = compare(dev, meta, reference, scores, limits, singles, mixed, fixture)
    report.update(nodes=profile, bytes=(folder / f"{precision}.onnx").stat().st_size)
    return report


def export(source: Source, settings: Execution, device: torch.device) -> dict[str, Any]:
    base = storage()
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    dev = load_partition("sms", "dev", "research")
    limits = tolerances()
    inputs = {"dev_order": fingerprint([r.uid for r in dev]), "limits": sha(LIMITS)}
    modes: tuple[tuple[Precision, Device], ...] = (
        (("linear", "cpu"),) if source == "selected" else MODES
    )
    results = {}
    with tempfile.TemporaryDirectory(dir=base) as temp:
        work = Path(temp)
        folder = work / "bundle"
        meta, reference, fixture = build(source, work, folder, dev, settings, device, inputs)
        for precision, backend in modes:
            name = f"{backend}_{precision}"
            result = benchmark(
                folder,
                meta,
                precision,
                backend,
                settings,
                dev,
                reference,
                fixture,
                limits[precision],
            )
            results[name] = result
            print(
                json.dumps(
                    {
                        "source": source,
                        "backend": name,
                        "status": result["status"],
                        "failed": result["failed"],
                        "differences": result["differences"],
                        "bytes": result["bytes"],
                    }
                ),
                flush=True,
            )
            gc.collect()
        if sha(LIMITS) != inputs["limits"]:
            raise ValueError("Changed acceptance criteria")
        atomic(folder / "parity.json", canonical(results))
        run = Run(
            task="sms",
            stage="onnx",
            mode="research",
            seed=settings.seed,
            source_code=code_hash(PROJECT),
            inputs=inputs,
            split=meta.split,
            software=runtime_versions(),
            model_revisions={}
            if source == "selected"
            else {DISTIL: specification(DISTIL).revision},
            configuration={
                "source": source,
                "threads": settings.threads,
                "batch": BATCH,
                "opset": 17,
                "accelerator": torch.cuda.get_device_name(device),
                "variants": list(results),
            },
        )
        files: dict[str, tuple[Path, Kind]] = {}
        for path in folder.rglob("*"):
            if path.is_file():
                kind: Kind = "model" if path.suffix == ".onnx" else "configuration"
                if path.name == "parity.json":
                    kind = "report"
                files[path.relative_to(folder).as_posix()] = (path, kind)
        publish(base, run, files)
    report = Report(
        run=run,
        device="cpu" if source == "selected" else f"cpu+{device}",
        wall_seconds=time.monotonic() - start,
        peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_vram_mib=torch.cuda.max_memory_allocated(device) / 2**20
        if source != "selected"
        else None,
        parameters=run.configuration,
        metrics={
            f"{k}.{metric}": float(value)
            for k, r in results.items()
            for metric, value in {
                **r["differences"],
                "bytes": r["bytes"],
                "changed": r["decision_changes"],
            }.items()
        },
        intervals={},
        failures=[],
    )
    record = log_report(base, report)
    save(base / "reports" / run.key / f"{record}.json", report)
    save(base / "onnx" / "sms" / source / "run.json", run)
    return {"source": source, "run": run.key, "record": record, "seconds": report.wall_seconds}


def run_all(settings: Execution) -> None:
    probe("cuda", settings)
    device = select_device("cuda", settings.cuda_index)
    for source in SOURCES:
        print(json.dumps(export(source, settings, device)), flush=True)
