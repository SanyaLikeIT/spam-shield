"""Frozen MiniLM features with ordered identifiers and verified local caching."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from pydantic import Field
from safetensors.numpy import load, save

from .backbones import snapshot, specification, tokenizer
from .batches import encode, pad
from .engine import require_cuda
from .partitions import Example, serialize, split_key
from .records import (
    Digest,
    Record,
    Run,
    Task,
    atomic,
    canonical,
    code_hash,
    fingerprint,
    runtime_versions,
    safe_child,
    sha,
)
from .vault import PROJECT, storage

ENGLISH = "sentence-transformers/all-MiniLM-L6-v2"
MULTILINGUAL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
WIDTH = 384
Matrix = NDArray[np.float32]


def identifiers(rows: list[Example]) -> list[str]:
    uids = [r.uid for r in rows]
    if not uids or len(uids) != len(set(uids)):
        raise ValueError("Missing or repeated identifier")
    return uids


def validate(matrix: Matrix, count: int) -> None:
    if (
        matrix.shape != (count, WIDTH)
        or matrix.dtype != np.float32
        or not np.isfinite(matrix).all()
        or np.any(np.linalg.norm(matrix, axis=1) < 1e-8)
    ):
        raise ValueError("Invalid embedding matrix")


class Features(Record):
    task: Task
    name: str
    revision: str
    limit: int
    normalize: bool
    batch_size: int = Field(default=32, gt=0)


def settings_for(task: Task) -> Features:
    name = MULTILINGUAL if task == "toxicity" else ENGLISH
    return Features(
        task=task,
        name=name,
        revision=specification(name).revision,
        limit={"sms": 128, "email": 256, "toxicity": 128}[task],
        normalize=name == ENGLISH,
    )


def identity(spec: Features, rows: list[Example], device: str, seed: int) -> Run:
    return Run(
        task=spec.task,
        stage="minilm",
        mode="research",
        seed=seed,
        source_code=code_hash(PROJECT),
        software=runtime_versions(),
        configuration={
            "features": spec.model_dump(),
            "device": device,
            "threads": torch.get_num_threads(),
            "cuda": torch.version.cuda,
            "pooling": "masked_mean",
            "dtype": "float32",
            "width": WIDTH,
            "head": "L2 logistic",
            "C": 1.0,
            "fit_folds": list(range(2, 10)),
            "calibration_fold": 1,
        },
        inputs={
            "order": fingerprint(identifiers(rows)),
            "rows": hashlib.sha256(serialize(rows)).hexdigest(),
            "source": fingerprint(specification(spec.name).model_dump()),
        },
        split=split_key(spec.task),
        model_revisions={spec.name: spec.revision},
    )


def pool(hidden: torch.Tensor, mask: torch.Tensor, normalize: bool) -> torch.Tensor:
    if hidden.ndim != 3 or mask.shape != hidden.shape[:2] or (mask.sum(dim=1) == 0).any():
        raise ValueError("Invalid attention mask")
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    means = (hidden * weights).sum(dim=1) / weights.sum(dim=1)
    return torch.nn.functional.normalize(means, dim=1) if normalize else means


class Encoder:
    def __init__(self, spec: Features, device: torch.device, download: bool):
        from transformers import AutoModel

        require_cuda(device)
        if spec != settings_for(spec.task):
            raise ValueError("Unknown embedding configuration")
        folder = snapshot(spec.name, download=download)
        modules = json.loads((folder / "modules.json").read_bytes())
        pooling = json.loads((folder / "1_Pooling/config.json").read_bytes())
        config = json.loads((folder / "sentence_bert_config.json").read_bytes())
        if (
            not pooling["pooling_mode_mean_tokens"]
            or pooling["word_embedding_dimension"] != WIDTH
            or spec.limit > config["max_seq_length"]
            or modules[-1]["type"].endswith(".Normalize") != spec.normalize
        ):
            raise ValueError("Incompatible sentence encoder")
        self.device = device
        self.spec = spec
        self.tok = tokenizer(spec.name)
        self.model = AutoModel.from_pretrained(
            folder,
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
            attn_implementation="eager",
        )
        self.model.requires_grad_(False).eval().to(device)
        if self.model.config.hidden_size != WIDTH or any(
            p.requires_grad or p.device != device for p in self.model.parameters()
        ):
            raise RuntimeError("Incorrect frozen encoder placement")

    @torch.inference_mode()
    def transform(self, tokens: list[list[int]], batch_size: int) -> Matrix:
        if not tokens or batch_size < 1:
            raise ValueError("Expected positive batch size and input count")
        indices = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
        output = np.empty((len(indices), WIDTH), dtype=np.float32)
        for start in range(0, len(indices), batch_size):
            ix = indices[start : start + batch_size]
            inputs = pad([tokens[i] for i in ix], self.tok.pad_token_id, self.device)
            hidden = self.model(**inputs).last_hidden_state
            values = pool(hidden, inputs["attention_mask"], self.spec.normalize)
            if (
                values.device != self.device
                or values.requires_grad
                or values.shape != (len(ix), WIDTH)
            ):
                raise RuntimeError("Invalid GPU embedding output")
            output[ix] = values.cpu().numpy()
        validate(output, len(tokens))
        if any(p.grad is not None for p in self.model.parameters()):
            raise RuntimeError("Unexpected encoder gradients")
        return output

    def compute(self, rows: list[Example]) -> tuple[Matrix, float, int]:
        tokens = encode(self.tok, rows, self.spec.limit)
        size = self.spec.batch_size
        while True:
            try:
                matrix = self.transform(tokens, size)
                break
            except torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
            torch.cuda.empty_cache()
            size = max(1, size // 2)
        probe = list(
            dict.fromkeys(
                [
                    0,
                    len(rows) // 2,
                    len(rows) - 1,
                    min(range(len(rows)), key=lambda i: len(tokens[i])),
                    max(range(len(rows)), key=lambda i: len(tokens[i])),
                ]
            )
        )
        single = self.transform([tokens[i] for i in probe], 1)
        np.testing.assert_allclose(single, matrix[probe], rtol=1e-4, atol=2e-5)
        return matrix, float(np.max(np.abs(single - matrix[probe]))), size


class Cache(Record):
    key: Digest
    sha256: Digest
    order: Digest
    batch_size: int = Field(gt=0)
    max_difference: float = Field(ge=0)


def _uid_matrix(rows: list[Example]) -> NDArray[np.uint8]:
    return np.frombuffer(bytes.fromhex("".join(identifiers(rows))), dtype=np.uint8).reshape(-1, 32)


def write_cache(
    folder: Path, run: Run, rows: list[Example], matrix: Matrix, difference: float, size: int
) -> None:
    validate(matrix, len(rows))
    if (
        fingerprint(identifiers(rows)) != run.inputs["order"]
        or hashlib.sha256(serialize(rows)).hexdigest() != run.inputs["rows"]
    ):
        raise ValueError("Incompatible embedding order")
    target = folder / "features.safetensors"
    atomic(target, save({"uids": _uid_matrix(rows), "vectors": matrix}))
    cache = Cache(
        key=run.key,
        sha256=sha(target),
        order=run.inputs["order"],
        batch_size=size,
        max_difference=difference,
    )
    atomic(folder / "cache.json", canonical(cache.model_dump()))


def read_cache(folder: Path, run: Run, rows: list[Example]) -> tuple[Matrix, Cache]:
    cache = Cache.model_validate_json(safe_child(folder, "cache.json").read_bytes())
    if (
        cache.key != run.key
        or cache.order != fingerprint(identifiers(rows))
        or cache.order != run.inputs["order"]
        or run.inputs["rows"] != hashlib.sha256(serialize(rows)).hexdigest()
    ):
        raise ValueError("Stale embedding key or row order")
    data = safe_child(folder, "features.safetensors").read_bytes()
    if hashlib.sha256(data).hexdigest() != cache.sha256:
        raise ValueError("Embedding checksum mismatch")
    tensors = load(data)
    if set(tensors) != {"uids", "vectors"} or not np.array_equal(
        tensors["uids"], _uid_matrix(rows)
    ):
        raise ValueError("Unexpected embedding identifiers")
    matrix = tensors["vectors"]
    validate(matrix, len(rows))
    return matrix, cache


def extract(
    run: Run, spec: Features, rows: list[Example], device: torch.device, download: bool
) -> tuple[Matrix, Cache, bool]:
    require_cuda(device)
    if run.configuration["features"] != spec.model_dump() or run.task != spec.task:
        raise ValueError("Mismatched feature key")
    folder = storage() / "embeddings" / run.key
    hit = (folder / "cache.json").exists()
    if not hit:
        encoder = Encoder(spec, device, download)
        matrix, difference, size = encoder.compute(rows)
        write_cache(folder, run, rows, matrix, difference, size)
    restored, cache = read_cache(folder, run, rows)
    return restored, cache, hit
