"""Deterministic, resumable CUDA fine-tuning on grouped training folds."""

import gc
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import torch
from pydantic import Field, model_validator
from safetensors.torch import load_file
from torch.amp.grad_scaler import GradScaler
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from .backbones import BERT, DISTIL, ROBERTA, XLM, snapshot, specification, tokenizer
from .batches import LENGTHS, Inner, encode, inner_split, order, pad
from .checkpoints import (
    Cursor,
    best_weights,
    checkpoint,
    randomness,
    reset_randomness,
    restore_step,
    seed_all,
)
from .classic import language_ap
from .diagnostics import probe, select_device
from .paired import capture
from .partitions import load_partition, serialize, split_key
from .records import Record, Run, Task, code_hash, fingerprint, runtime_versions, sha
from .settings import Execution
from .vault import PROJECT


class Plan(Record):
    task: Task = "sms"
    name: str = DISTIL
    profile: Literal["pilot", "research"] = "pilot"
    epochs: int = Field(default=2, ge=1, le=3)
    patience: int = Field(default=1, ge=1, le=3)
    rate: float = Field(default=2e-5, gt=0, lt=1)
    microbatch: Literal[1, 2] = 2
    accumulation: int = Field(default=8, ge=1)
    interval: int = Field(default=100, ge=1)
    paired: bool = False

    @property
    def effective(self) -> int:
        return self.microbatch * self.accumulation

    @model_validator(mode="after")
    def compatible(self) -> Self:
        allowed = {"sms": (BERT, DISTIL, ROBERTA), "email": (DISTIL,), "toxicity": (XLM,)}
        if self.name not in allowed[self.task]:
            raise ValueError("Unsupported task and backbone")
        if self.paired and (self.task != "sms" or self.name != DISTIL):
            raise ValueError("Only SMS DistilBERT runs support pairing")
        return self


@dataclass(frozen=True)
class Guidance:
    initial: Path
    logits: torch.Tensor
    alpha: float
    temperature: float


@dataclass(frozen=True)
class Job:
    plan: Plan
    run: Run
    rows: Inner
    device: torch.device
    path: Path
    pad_id: int
    train_ids: list[list[int]]
    valid_ids: list[list[int]]
    guidance: Guidance | None = None

    @property
    def steps(self) -> int:
        return math.ceil(len(self.rows.train) / self.plan.effective)


def prepare(settings: Execution, plan: Plan, download: bool, *, english_only: bool = False) -> Job:
    if english_only and plan.task != "toxicity":
        raise ValueError("English-only transfer is specific to toxicity")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    info = probe("cuda", settings)
    device = select_device("cuda", settings.cuda_index)
    torch.use_deterministic_algorithms(True)
    rows = inner_split(
        load_partition(plan.task, "train", plan.profile),
        settings.seed,
        pilot=plan.profile == "pilot",
    )
    if english_only:
        rows = rows.english()
    path = snapshot(plan.name, download=download)
    tok = tokenizer(plan.name)
    length = LENGTHS[plan.task]
    spec = specification(plan.name)
    run = Run(
        task=plan.task,
        stage="engine",
        mode=plan.profile,
        seed=settings.seed,
        source_code=code_hash(PROJECT),
        software=runtime_versions(),
        configuration={
            "plan": plan.model_dump(),
            "tokens": length,
            "amp": "float16",
            "gpu": info["gpu"],
            "cuda": info["cuda_build"],
            "threads": settings.threads,
            "device": str(device),
            "deterministic": True,
            "optimizer": "AdamW",
            "schedule": "linear",
            "selection": "fixed_budget" if plan.paired else "mean_language_ap",
            "effective_batch": plan.effective,
            "english_only": english_only,
        },
        inputs={
            "backbone": fingerprint(spec.model_dump()),
            "training": hashlib.sha256(serialize(rows.train)).hexdigest(),
            "validation": hashlib.sha256(serialize(rows.validation)).hexdigest(),
            "calibration": hashlib.sha256(serialize(rows.calibration)).hexdigest(),
        },
        split=split_key(plan.task),
        model_revisions={plan.name: spec.revision},
    )
    return Job(
        plan,
        run,
        rows,
        device,
        path,
        tok.pad_token_id,
        encode(tok, rows.train, length),
        encode(tok, rows.validation, length),
    )


def objective(
    logits: torch.Tensor,
    labels: torch.Tensor,
    teacher: torch.Tensor | None = None,
    *,
    alpha: float = 0.5,
    temperature: float = 2.0,
) -> torch.Tensor:
    if not 0 <= alpha <= 1 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid distillation parameters")
    hard = F.cross_entropy(logits.float(), labels)
    if teacher is None or alpha == 0:
        return hard
    if teacher.shape != logits.shape:
        raise ValueError("Teacher and student logits must align")
    soft = F.kl_div(
        F.log_softmax(logits.float() / temperature, dim=-1),
        F.softmax(teacher.detach().float() / temperature, dim=-1),
        reduction="batchmean",
    )
    return (1 - alpha) * hard + alpha * temperature**2 * soft


def require_cuda(device: torch.device) -> None:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")


def classifier(job: Job, micro: int) -> Any:
    from transformers import AutoModelForSequenceClassification

    require_cuda(job.device)
    labels = ["non_toxic", "toxic"] if job.plan.task == "toxicity" else ["ham", "spam"]
    model = AutoModelForSequenceClassification.from_pretrained(
        job.path,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        id2label=dict(enumerate(labels)),
        label2id={name: i for i, name in enumerate(labels)},
        attn_implementation="eager",
    )
    if micro == 1:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(job.device)
    if any(p.device != job.device for p in model.parameters()):
        raise RuntimeError("Incorrect parameter placement")
    return model


@torch.inference_mode()
def predict(
    model: Any, ids: list[list[int]], pad_id: int, device: torch.device, batch_size: int
) -> torch.Tensor:
    require_cuda(device)
    return inference_logits(model, ids, pad_id, device, batch_size)


@torch.inference_mode()
def inference_logits(
    model: Any, ids: list[list[int]], pad_id: int, device: torch.device, batch_size: int
) -> torch.Tensor:
    if device.type not in {"cpu", "cuda"} or batch_size < 1 or not ids:
        raise ValueError("Unsupported inference device or batch")
    model.eval()
    outputs = []
    for i in range(0, len(ids), batch_size):
        batch = pad(ids[i : i + batch_size], pad_id, device)
        logits = model(**batch).logits
        if logits.device != device:
            raise RuntimeError("Incorrect inference placement")
        outputs.append(logits.float())
    combined = torch.cat(outputs)
    if combined.shape != (len(ids), 2) or not torch.isfinite(combined).all():
        raise ValueError("Invalid prediction")
    return combined.cpu()


def reduced_batch(plan: Plan, micro: int) -> int:
    if micro != 2 or plan.effective % 2:
        raise RuntimeError("CUDA exhausted at microbatch one. A GPU with more memory is required.")
    return 1


class Trainer:
    def __init__(self, job: Job, folder: Path, micro: int, resume: bool):
        require_cuda(job.device)
        seed_all(job.run.seed)
        self.job, self.folder = job, folder
        self.model = classifier(job, micro)
        if job.guidance is not None:
            guide = job.guidance
            if (
                not job.plan.paired
                or guide.logits.shape != (len(job.train_ids), 2)
                or guide.logits.device != job.device
                or guide.logits.requires_grad
                or not torch.isfinite(guide.logits).all()
                or sha(guide.initial) != job.run.inputs["initial"]
            ):
                raise ValueError("Invalid paired model inputs")
            self.model.load_state_dict(load_file(guide.initial), strict=True)
        design_sha = None
        if job.plan.paired and not resume:
            design_sha = capture(folder, self.model, job, micro)
        self.optimizer = AdamW(self.model.parameters(), lr=job.plan.rate, foreach=False)
        self.scheduler = LambdaLR(
            self.optimizer, lambda n: max(0.0, 1 - n / (job.steps * job.plan.epochs))
        )
        self.scaler = GradScaler("cuda", init_scale=1024)
        self.cursor = Cursor(epoch=0, offset=0, step=0, microbatch=micro, design_sha=design_sha)
        if resume:
            cursor, state = restore_step(folder, job.run)
            self.model.load_state_dict(state["model"], strict=True)
            self.optimizer.load_state_dict(state["optimizer"])
            self.scheduler.load_state_dict(state["scheduler"])
            self.scaler.load_state_dict(state["scaler"])
            self.cursor = cursor
            if (
                self.scheduler.last_epoch != cursor.step
                or cursor.offset > len(job.train_ids)
                or len(cursor.curve) != cursor.epoch
                or cursor.step
                != cursor.epoch * job.steps + math.ceil(cursor.offset / job.plan.effective)
            ):
                raise ValueError("Invalid sampler or update state")
            reset_randomness(state["rng"], job.device)
        if job.guidance is not None and self.cursor.design_sha != job.run.inputs["design"]:
            raise ValueError("Distillation must match the supervised design")
        self.started = time.monotonic() - self.cursor.seconds

    def save(self) -> None:
        c = self.cursor.model_copy(update={"seconds": time.monotonic() - self.started})
        checkpoint(
            self.folder,
            self.job.run,
            c,
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "scaler": self.scaler.state_dict(),
                "rng": randomness(self.job.device),
            },
        )
        print(
            json.dumps(
                {
                    "checkpoint_step": c.step,
                    "offset": c.offset,
                    "epoch": c.epoch,
                    "microbatch": c.microbatch,
                    "accumulation": self.job.plan.effective // c.microbatch,
                    "finished": c.finished,
                }
            ),
            flush=True,
        )
        self.cursor = c

    def update(self, indices: list[int]) -> float:
        job = self.job
        micro = self.cursor.microbatch
        self.model.train()
        for _ in range(10):
            self.optimizer.zero_grad(set_to_none=True)
            total = torch.zeros((), device=job.device)
            for i in range(0, len(indices), micro):
                ix = indices[i : i + micro]
                batch = pad([job.train_ids[k] for k in ix], job.pad_id, job.device)
                labels = torch.tensor([job.rows.train[k].label for k in ix], device=job.device)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = self.model(**batch).logits
                    if logits.device != job.device or logits.shape != (len(ix), 2):
                        raise RuntimeError("Invalid training logits")
                    guide = job.guidance
                    if guide is None:
                        loss = objective(logits, labels)
                    else:
                        loss = objective(
                            logits,
                            labels,
                            guide.logits[ix],
                            alpha=guide.alpha,
                            temperature=guide.temperature,
                        )
                    loss = loss * (len(ix) / len(indices))
                torch.autograd.backward(self.scaler.scale(loss))
                total += loss.detach()
            if not torch.isfinite(total):
                raise ValueError("Non-finite training loss")
            if self.cursor.step == 0 and any(
                p.grad is None or p.grad.device != job.device
                for p in self.model.parameters()
                if p.requires_grad
            ):
                raise RuntimeError("Missing or misplaced gradient")
            before = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scaler.get_scale() >= before:
                self.scheduler.step()
                return float(total)
            self.cursor = self.cursor.model_copy(
                update={"failures": [*self.cursor.failures, "amp_overflow"]}
            )
        raise RuntimeError("Persistent AMP overflow")

    def validate(self) -> None:
        job = self.job
        c = self.cursor
        logits = predict(self.model, job.valid_ids, job.pad_id, job.device, c.microbatch)
        scores = (logits[:, 1] - logits[:, 0]).double().numpy()
        per_language = language_ap(job.rows.validation, scores)
        ap = float(np.mean(list(per_language.values())))
        previous = [entry["ap"] for entry in c.curve]
        best = c.best
        if job.plan.paired:
            if c.epoch + 1 == job.plan.epochs:
                best = best_weights(self.folder, self.model)
        elif not previous or ap > max(previous):
            best = best_weights(self.folder, self.model)
        entry = {
            "step": float(c.step),
            "ap": ap,
            "loss": c.loss_sum / len(job.train_ids),
            **{f"ap_{k}": v for k, v in per_language.items()},
        }
        history = previous + [ap]
        stop = len(history) >= job.plan.epochs or (
            not job.plan.paired
            and len(history) - 1 - history.index(max(history)) >= job.plan.patience
        )
        self.cursor = c.model_copy(
            update={
                "epoch": c.epoch + 1,
                "curve": [*c.curve, entry],
                "offset": 0,
                "loss_sum": 0.0,
                "best": best,
                "finished": stop,
            }
        )

    def run(self) -> Cursor:
        job = self.job
        while not self.cursor.finished:
            indices = order(len(job.train_ids), job.run.seed, self.cursor.epoch)
            while self.cursor.offset < len(indices):
                start = self.cursor.offset
                group = indices[start : start + job.plan.effective]
                loss = self.update(group)
                c = self.cursor
                self.cursor = c.model_copy(
                    update={
                        "step": c.step + 1,
                        "offset": start + len(group),
                        "loss_sum": c.loss_sum + loss * len(group),
                    }
                )
                if self.cursor.step % job.plan.interval == 0 and self.cursor.offset < len(indices):
                    self.save()
            self.validate()
            self.save()
        return self.cursor


def train(job: Job, folder: Path, resume: bool) -> Cursor:
    require_cuda(job.device)
    if not resume and (folder / "latest.json").exists():
        raise ValueError("Existing experiment. Use --resume or an independent attempt.")
    micro: int = job.plan.microbatch
    if resume:
        from .checkpoints import Pointer

        pointer = Pointer.model_validate_json((folder / "latest.json").read_bytes())
        if pointer.key != job.run.key:
            raise ValueError("Changed inputs or configuration")
        micro = pointer.cursor.microbatch
    while True:
        trainer = None
        try:
            trainer = Trainer(job, folder, micro, resume)
            if trainer.cursor.microbatch != micro or (not resume and micro != job.plan.microbatch):
                trainer.cursor = trainer.cursor.model_copy(
                    update={"microbatch": micro, "failures": [*trainer.cursor.failures, "cuda_oom"]}
                )
                trainer.save()
            return trainer.run()
        except torch.cuda.OutOfMemoryError:
            del trainer
        gc.collect()
        torch.cuda.empty_cache()
        micro = reduced_batch(job.plan, micro)
        resume = (folder / "latest.json").exists()
