"""SMS encoder comparison with fixed dev policies and controlled input lengths."""

import gc
import json
import resource
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from .backbones import ROBERTA
from .calibration import Values, evaluate, reliability
from .contrast import dev_scores, paired_ap
from .diagnostics import select_device
from .engine import Plan
from .finetune import run_training
from .partitions import Example, load_partition, split_key
from .records import (
    Receipt,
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
from .settings import Execution
from .tracking import client, log_report
from .transformer import NAMES, Transformer, compatible
from .vault import PROJECT, publish, restore, storage

LIMITS = (64, 128, 256)


def measurements(run: Run) -> tuple[str, dict[str, float | None]]:
    tracking = client(storage())
    for path in sorted((storage() / "reports" / run.key).glob("*.json")):
        report = Report.model_validate_json(path.read_bytes())
        entry = tracking.get_run(path.stem)
        if report.run != run or entry.data.params["report"] != fingerprint(
            report.model_dump(mode="json")
        ):
            raise ValueError("Inconsistent training report")
        if entry.info.status == "FINISHED":
            return sha(path), {
                **{
                    k: report.metrics[k]
                    for k in ("updates", "parameters", "weight_bytes", "train_seconds")
                },
                "peak_ram_mib": report.peak_ram_mib,
                "peak_vram_mib": report.peak_vram_mib,
            }
    raise ValueError("Missing complete training report")


def sensitivity(model: Transformer, rows: list[Example], baseline: Values) -> dict[str, Any]:
    y = np.asarray([r.label for r in rows], dtype=np.float64)
    original = model.calibration.predict(baseline)
    decisions = [model.policy_for("en").decide(float(p)) for p in original]
    results = {}
    for length in LIMITS:
        margins = model.score(rows, length)
        prob = model.calibration.predict(margins)
        changed = sum(
            model.policy_for("en").decide(float(p)) != d
            for p, d in zip(prob, decisions, strict=True)
        )
        if length == model.limit:
            np.testing.assert_allclose(margins, baseline, atol=2e-5, rtol=2e-5)
            if changed:
                raise ValueError("Decisions changed after restoring classifier")
        results[str(length)] = {
            "ap": float(average_precision_score(y, margins)),
            "changed_decisions": changed,
            "mean_probability_change": float(np.abs(prob - original).mean()),
            "brier": reliability(y, prob)["brier"],
            "flags": evaluate(model.policy_for("en"), y, prob)["flags"],
        }
    return results


def compare(settings: Execution) -> dict[str, Any]:
    base = storage()
    started = time.monotonic()
    device = select_device("cuda", settings.cuda_index)
    torch.cuda.reset_peak_memory_stats(device)
    dev = load_partition("sms", "dev", "research")
    inputs = {"dev_order": fingerprint([r.uid for r in dev])}
    stats = {}
    scores = {}
    revisions = {}
    groups = None
    for stage in NAMES:
        run = Run.model_validate_json((base / stage / "sms/research/run.json").read_bytes())
        name = compatible(run, "sms", stage)
        signature = {k: run.inputs[k] for k in ("training", "validation", "calibration")}
        if (
            run.mode != "research"
            or run.seed != settings.seed
            or run.configuration["tokens"] != 128
            or (groups is not None and groups != signature)
        ):
            raise ValueError("Inconsistent training groups or configuration")
        groups = signature
        inputs[stage] = run.key
        revisions[name] = run.model_revisions[name]
        inputs[stage + "_report"], cost = measurements(run)
        receipt = Receipt.model_validate_json(
            (base / "index" / run.key / "receipt.json").read_bytes()
        )
        with tempfile.TemporaryDirectory(dir=base) as temp:
            payload = restore(base, run, receipt, Path(temp))
            scores[stage], summary = dev_scores(payload, dev)
            model = Transformer.load(run, receipt, payload, device)
            details = sensitivity(model, dev, scores[stage])
            stats[stage] = {**summary, "cost": cost, "lengths": details}
            del model
            gc.collect()
            torch.cuda.empty_cache()
        print(
            json.dumps(
                {
                    "encoder": stage,
                    "dev_ap": summary["ap"],
                    "length_changes": {k: v["changed_decisions"] for k, v in details.items()},
                }
            ),
            flush=True,
        )
    differences = paired_ap(dev, scores, "roberta", settings.seed)
    study = Run(
        task="sms",
        stage="encoder_comparison",
        mode="research",
        seed=settings.seed,
        source_code=code_hash(PROJECT),
        software=runtime_versions(),
        inputs=inputs,
        configuration={
            "limits": list(LIMITS),
            "fixed_policy_length": 128,
            "bootstrap": differences["repeats"],
            "gpu": torch.cuda.get_device_name(device),
        },
        split=split_key("sms"),
        model_revisions=revisions,
    )
    comparison = {"models": stats, "paired_ap": differences}
    path = base / study.stage / study.key / "comparison.json"
    atomic(path, canonical(comparison))
    publish(base, study, {path.name: (path, "report")})
    report = Report(
        run=study,
        device=str(device),
        wall_seconds=time.monotonic() - started,
        peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_vram_mib=torch.cuda.max_memory_allocated(device) / 2**20,
        parameters=study.configuration,
        metrics={f"delta.{k}": v["delta"] for k, v in differences["contrasts"].items()},
        intervals={
            f"delta.{n}": tuple(v["interval"]) if v["interval"] else None
            for n, v in differences["contrasts"].items()
        },
        failures=[],
    )
    record = log_report(base, report)
    save(base / "reports" / study.key / f"{record}.json", report)
    save(base / study.stage / study.task / "run.json", study)
    return {"study": study.key, "tracking": record, "paired_ap": differences}


def roberta(settings: Execution, resume: bool, download: bool) -> dict[str, Any]:
    plan = Plan(name=ROBERTA, profile="research", epochs=2)
    result = run_training(settings, plan, "roberta", resume, download)
    return {**result, "comparison": compare(settings)}
