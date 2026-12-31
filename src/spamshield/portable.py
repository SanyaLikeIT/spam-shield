"""Checked input adapters and explicit ONNX Runtime provider selection."""

import json
from collections import Counter
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import onnx
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from numpy.typing import NDArray
from pydantic import Field, model_validator

from .backbones import DISTIL, specification
from .calibration import Calibration, Policy, Values, binary_scores
from .diagnostics import select_device
from .linear import Bundle, load_bundle, sparse
from .records import Digest, Receipt, Record, Run, Task, sha
from .settings import Device
from .transformer import languages

Precision = Literal["linear", "fp32", "fp16", "int8"]
PROVIDER = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}
MATRIX = {
    "MatMul",
    "MatMulInteger",
    "Gemm",
    "FusedMatMul",
    "Attention",
    "QAttention",
    "DynamicQuantizeMatMul",
    "MatMulIntegerToFloat",
    "MultiHeadAttention",
}
MODES: tuple[tuple[Precision, Device], ...] = (
    ("fp32", "cpu"),
    ("int8", "cpu"),
    ("fp32", "cuda"),
    ("fp16", "cuda"),
)
SPARSE = {"indices": "tensor(int64)", "values": "tensor(double)"}
TOKENS = {"input_ids": "tensor(int64)", "attention_mask": "tensor(int64)"}
Feed = dict[str, NDArray[Any]]


class Manifest(Record):
    task: Task
    source: Literal["selected", "student", "distilled"]
    trained: Digest
    split: Digest
    labels: list[str]
    calibration: Calibration
    policies: dict[str, Policy]
    limit: int = Field(gt=1, le=4096)
    inputs: dict[str, str]
    versions: dict[str, str]
    assets: dict[str, Digest]

    @model_validator(mode="after")
    def compatible(self) -> Self:
        linear = self.source == "selected"
        labels = ["non_toxic", "toxic"] if self.task == "toxicity" else ["ham", "spam"]
        expected = (
            {"linear.onnx", "vectorizer.json"}
            if linear
            else {
                "fp32.onnx",
                "fp16.onnx",
                "int8.onnx",
                *(
                    "tokenizer/" + f
                    for f in specification(DISTIL).files
                    if f != "model.safetensors"
                ),
            }
        )
        if (
            self.labels != labels
            or set(self.policies) != set(languages(self.task))
            or any(p.task != self.task for p in self.policies.values())
            or self.inputs != (SPARSE if linear else TOKENS)
            or set(self.assets) != expected
            or not linear
            and (self.task != "sms" or self.limit != 128 or self.calibration.kind != "logit")
        ):
            raise ValueError("Invalid portable metadata")
        return self


def sparse_inputs(transform: Any, texts: list[str]) -> Feed:
    x = sparse(transform.transform(texts))
    lengths = np.diff(x.indptr)
    shape = (len(texts), max(1, int(lengths.max())))
    indices = np.zeros(shape, dtype=np.int64)
    values = np.zeros(shape, dtype=np.float64)
    for i, size in enumerate(lengths):
        start, end = x.indptr[i : i + 2]
        indices[i, :size] = x.indices[start:end]
        values[i, :size] = x.data[start:end]
    return {"indices": indices, "values": values}


def check_profile(path: Path, device: Device, linear: bool) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter[str]] = {}
    for event in json.loads(path.read_bytes()):
        info = event.get("args", {})
        if event.get("cat") != "Node" or not info.get("provider"):
            continue
        provider, op = info["provider"], info["op_name"]
        counts.setdefault(provider, Counter())[op] += 1
    target = PROVIDER[device]
    heavy = {"Gather", "Mul", "ReduceSum"} if linear else MATRIX
    if not heavy.intersection(counts.get(target, {})) or any(
        name != target and heavy.intersection(ops) for name, ops in counts.items()
    ):
        raise RuntimeError("Incorrect compute placement")
    return {name: dict(ops) for name, ops in counts.items()}


def session(
    graph: Path,
    precision: Precision,
    device: Device,
    index: int,
    threads: int,
    profile: Path | None = None,
) -> Any:
    if (precision, device) not in (*MODES, ("linear", "cpu")):
        raise ValueError("Unsupported precision and device")
    provider = PROVIDER[device]
    if provider not in ort.get_available_providers():
        raise RuntimeError("Required ONNX provider unavailable")
    if device == "cuda":
        select_device(device, index)
        torch.empty(1, device=torch.device("cuda", index))
    onnx.checker.check_model(str(graph))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    if profile is not None:
        opts.enable_profiling = True
        opts.profile_file_prefix = str(profile)
    options = {"device_id": str(index), "use_tf32": "0"} if device == "cuda" else {}
    runtime = ort.InferenceSession(str(graph), sess_options=opts, providers=[(provider, options)])
    runtime.disable_fallback()
    if runtime.get_providers()[0] != provider:
        raise RuntimeError("Provider fallback")
    if device == "cuda" and int(runtime.get_provider_options()[provider]["device_id"]) != index:
        raise RuntimeError("Wrong GPU index")
    inputs = runtime.get_inputs()
    expected = SPARSE if precision == "linear" else TOKENS
    axes = ["batch", "active_features" if precision == "linear" else "sequence"]
    if {v.name: v.type for v in inputs} != expected or any(v.shape != axes for v in inputs):
        raise ValueError("Incorrect ONNX schema or dynamic axes")
    outputs = runtime.get_outputs()
    if len(outputs) != 1 or outputs[0].name != "logits" or outputs[0].shape != ["batch", 2]:
        raise ValueError("Unexpected ONNX outputs")
    return runtime


class Portable:
    def __init__(
        self,
        folder: Path,
        meta: Manifest,
        precision: Precision,
        device: Device,
        index: int,
        threads: int,
        profile: Path | None = None,
    ):
        self.meta = meta
        self.linear = meta.source == "selected"
        if self.linear != (precision == "linear"):
            raise ValueError("Unsupported graph")
        self.adapter: Any
        if self.linear:
            name = "vectorizer.json"
            bundle: Bundle = load_bundle(folder / name, meta.assets[name], meta.task, meta.split)
            if bundle.options.max_chars != meta.limit:
                raise ValueError("Wrong vectorizer limit")
            self.adapter = bundle.transformer()
        else:
            from transformers import AutoTokenizer

            for file, entry in specification(DISTIL).files.items():
                if file != "model.safetensors" and meta.assets["tokenizer/" + file] != entry.sha256:
                    raise ValueError("Unexpected tokenizer assets")
            self.adapter = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
                folder / "tokenizer", local_files_only=True, trust_remote_code=False, use_fast=True
            )
        name = f"{precision}.onnx"
        if sha(folder / name) != meta.assets[name]:
            raise ValueError("Invalid graph digest")
        self.runtime = session(folder / name, precision, device, index, threads, profile)

    @classmethod
    def load(
        cls,
        folder: Path,
        run: Run,
        receipt: Receipt,
        precision: Precision,
        device: Device,
        index: int,
        threads: int,
    ) -> "Portable":
        if receipt.key != run.key or run.mode != "research" or run.stage != "onnx":
            raise ValueError("Unexpected export run")
        receipt.verify(folder)
        meta = Manifest.model_validate_json((folder / "bundle.json").read_bytes())
        assets = {
            a.name: a.sha256
            for a in receipt.artifacts
            if a.name not in {"bundle.json", "parity.json"}
        }
        if (
            assets != meta.assets
            or meta.task != run.task
            or meta.split != run.split
            or meta.trained != run.inputs.get("trained")
            or meta.source != run.configuration.get("source")
            or meta.versions["onnxruntime"] != ort.__version__
        ):
            raise ValueError("Incompatible bundle")
        return cls(folder, meta, precision, device, index, threads)

    def inputs(self, texts: list[str]) -> Feed:
        if not 1 <= len(texts) <= 64:
            raise ValueError("Invalid ONNX batch size")
        if self.linear:
            return sparse_inputs(self.adapter, texts)
        batch = self.adapter(
            texts,
            max_length=self.meta.limit,
            padding=True,
            truncation=True,
            return_token_type_ids=False,
            return_tensors="np",
            verbose=False,
        )
        return {key: np.asarray(batch[key], dtype=np.int64) for key in TOKENS}

    def logits(self, texts: list[str]) -> Values:
        result = np.asarray(self.runtime.run(["logits"], self.inputs(texts))[0], dtype=np.float64)
        if result.shape != (len(texts), 2) or not np.isfinite(result).all():
            raise ValueError("Invalid ONNX prediction")
        return result

    def probability(self, texts: list[str]) -> Values:
        return self.meta.calibration.predict(binary_scores(self.logits(texts)))
