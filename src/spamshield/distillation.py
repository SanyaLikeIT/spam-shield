"""Train a second SMS student from a verified supervised initialization."""

import resource
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from .backbones import BERT, DISTIL, specification
from .contrast import dev_scores, paired_ap
from .engine import Guidance, Job, Plan, prepare
from .finetune import fit
from .paired import validate_design
from .partitions import load_partition
from .records import Receipt, Report, Run, atomic, canonical, fingerprint, save
from .settings import Execution
from .targets import read_targets
from .tracking import log_report
from .vault import publish, restore, storage


@dataclass(frozen=True)
class Source:
    run: Run
    folder: Path
    checks: dict[str, str]


def inputs(job: Job, stage: Literal["teacher", "student"], scratch: Path) -> Source:
    base = storage()
    run = Run.model_validate_json((base / stage / "sms" / job.run.mode / "run.json").read_bytes())
    name = BERT if stage == "teacher" else DISTIL
    if (
        run.stage != stage
        or run.task != "sms"
        or run.mode != job.run.mode
        or run.split != job.run.split
        or run.seed != job.run.seed
        or run.configuration["labels"] != ["ham", "spam"]
        or run.model_revisions != {name: specification(name).revision}
        or run.inputs["backbone"] != fingerprint(specification(name).model_dump())
        or any(
            run.inputs[k] != job.run.inputs[k] for k in ("training", "validation", "calibration")
        )
    ):
        raise ValueError("Incompatible distillation source")
    receipt = Receipt.model_validate_json((base / "index" / run.key / "receipt.json").read_bytes())
    return Source(
        run,
        restore(base, run, receipt, scratch / stage),
        {a.name: a.sha256 for a in receipt.artifacts},
    )


def guided(job: Job, teacher: Source, student: Source) -> Job:
    if (
        not job.plan.paired
        or job.plan.name != DISTIL
        or not job.run.split
        or student.run.configuration["plan"] != job.plan.model_dump()
        or student.run.configuration["selection"] != "fixed_budget"
        or student.run.configuration["gpu"] != job.run.configuration["gpu"]
        or any(
            student.run.software[k] != job.run.software[k]
            for k in ("torch", "transformers", "tokenizers", "numpy")
        )
    ):
        raise ValueError("Supervised plan or runtime mismatch")
    expected = job.steps * job.plan.epochs
    contract = validate_design(
        student.folder / "design.json",
        student.checks["design.json"],
        job,
        job.plan.microbatch,
        expected,
    )
    if contract.initial != student.checks["initial.safetensors"]:
        raise ValueError("Unverified initial state")
    weights = teacher.checks["best.safetensors"]
    targets = read_targets(
        teacher.folder / "teacher.json",
        teacher.checks["teacher.json"],
        weights,
        job.run.split,
        job.rows.train,
    )
    guide = Guidance(student.folder / "initial.safetensors", targets.to(job.device), 0.5, 2.0)
    run = job.run.model_copy(
        update={
            "configuration": {
                **job.run.configuration,
                "loss": "CE+KL",
                "alpha": guide.alpha,
                "temperature": guide.temperature,
            },
            "inputs": {
                **job.run.inputs,
                "student": student.run.key,
                "teacher": teacher.run.key,
                "initial": contract.initial,
                "design": student.checks["design.json"],
                "teacher_weights": weights,
                "logits": teacher.checks["teacher.json"],
            },
            "model_revisions": {**job.run.model_revisions, **teacher.run.model_revisions},
        }
    )
    return replace(job, run=run, guidance=guide)


def compare(job: Job, teacher: Source, student: Source, result: dict[str, Any]) -> dict[str, Any]:
    start = time.monotonic()
    base = storage()
    folder = base / "training" / job.run.key / "distilled"
    run = Run.model_validate_json((folder / "run.json").read_bytes())
    if run.key != result["run"] or result["metrics"]["updates"] != job.steps * job.plan.epochs:
        raise ValueError("Unmatched update budget")
    dev = load_partition("sms", "dev", job.run.mode)
    scores = {}
    stats = {}
    for name, path in {
        "teacher": teacher.folder,
        "student": student.folder,
        "distilled": folder,
    }.items():
        scores[name], stats[name] = dev_scores(path, dev)
    differences = paired_ap(dev, scores, "distilled", run.seed)
    comparison = {"models": stats, "paired_ap": differences}
    study = run.model_copy(
        update={
            "stage": "distillation_comparison",
            "inputs": {**run.inputs, "distilled": run.key},
            "configuration": {**run.configuration, "bootstrap": differences["repeats"]},
        }
    )
    path = folder / "paired.json"
    atomic(path, canonical(comparison))
    publish(base, study, {"paired.json": (path, "report")})
    report = Report(
        run=study,
        device="cpu",
        wall_seconds=time.monotonic() - start,
        peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_vram_mib=None,
        parameters=study.configuration,
        metrics={n: v["delta"] for n, v in differences["contrasts"].items()},
        intervals={
            n: tuple(v["interval"]) if v["interval"] else None
            for n, v in differences["contrasts"].items()
        },
        failures=[],
    )
    record = log_report(base, report)
    save(base / "reports" / study.key / f"{record}.json", report)
    save(base / study.stage / study.task / study.mode / "run.json", study)
    return {**comparison, "study": study.key, "tracking": record}


def distill(settings: Execution, resume: bool, download: bool) -> dict[str, Any]:
    plan = Plan(profile="research", paired=True)
    job = prepare(settings, plan, download)
    with tempfile.TemporaryDirectory(dir=storage()) as temporary:
        teacher = inputs(job, "teacher", Path(temporary))
        student = inputs(job, "student", Path(temporary))
        job = guided(job, teacher, student)
        result = fit(job, "distilled", resume)
        return {**result, "comparison": compare(job, teacher, student, result)}
