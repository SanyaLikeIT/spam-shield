"""Replay saved models before paired, fixed-policy development stress tests."""

import gc
import json
import resource
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .attribution import MAX_GROUPS, MAX_MASKS, contributions, local_effects, masking
from .calibrated import Calibrated, research_files
from .calibration import Policy, Values
from .contrast import dev_scores
from .diagnostics import probe, select_device
from .neutral import neutral
from .partitions import TASKS, Example, load_partition, split_key
from .records import (
    Report,
    Run,
    Task,
    atomic,
    canonical,
    code_hash,
    fingerprint,
    runtime_versions,
    save,
)
from .robustness import EDITS, REPEATS, decisions, edit, paired
from .settings import Execution
from .tracking import log_report
from .transformer import Transformer, languages
from .vault import PROJECT, publish, storage

Predict = Callable[[list[Example]], Values]


def evaluate_edits(
    task: Task,
    dev: list[Example],
    baseline: Values,
    predict: Predict,
    policies: dict[str, Policy],
    seed: int,
) -> dict[str, Any]:
    original = predict(dev)
    np.testing.assert_allclose(original, baseline, atol=2e-5, rtol=2e-5)
    if not np.array_equal(decisions(dev, original, policies), decisions(dev, baseline, policies)):
        raise ValueError("Decision mismatch after reload")
    results: dict[str, Any] = {}
    for kind in EDITS:
        variants = [row.model_copy(update={"text": edit(row.text, kind)}) for row in dev]
        results[kind] = {
            "modified": sum(r.text != v.text for r, v in zip(dev, variants, strict=True)),
            "paired": paired(dev, original, predict(variants), policies, seed),
        }
    if task == "toxicity":
        results["neutral"] = neutral(predict, policies, seed)
    return results


def evaluate_transformer(
    task: Task,
    dev: list[Example],
    model: Transformer,
    margins: Values,
    seed: int,
) -> dict[str, Any]:
    return evaluate_edits(
        task,
        dev,
        model.calibration.predict(margins),
        lambda rows: model.calibration.predict(model.score(rows)),
        model.policies,
        seed,
    )


def explain_linear(model: Calibrated, rows: list[Example]) -> dict[str, float]:
    errors, rmses, shap_errors = [], [], []
    for row in rows:
        result = contributions(model.bundle, row.text)
        total = (
            result["intercept"] + result["remainder"] + sum(x["value"] for x in result["effects"])
        )
        errors.append(abs(float(model.bundle.score([row.text])[0]) - total))
        local = local_effects(row.text[: model.bundle.options.max_chars], model.probability)
        shap = local["shap"]
        shap_errors.append(abs(local["probability"] - (shap["base"] + sum(shap["effects"]))))
        rmses.append(local["lime"]["weighted_rmse"])
    if max(errors + shap_errors) > 1e-8:
        raise ValueError("Failed explanation reconstruction")
    return {
        "n": len(rows),
        "max_margin_error": max(errors),
        "max_shap_error": max(shap_errors),
        "mean_lime_rmse": float(np.mean(rmses)),
    }


def explain_tokens(model: Transformer, rows: list[Example]) -> dict[str, float]:
    effects = []
    for row in rows:
        result = masking(model, row)
        effects.extend(result["effects"])
    return {
        "n": len(rows),
        "masked": len(effects),
        "mean_absolute_effect": float(np.abs(effects).mean()),
    }


def probes(task: Task, dev: list[Example]) -> list[Example]:
    return [
        row
        for language in languages(task)
        for row in sorted(
            (r for r in dev if r.language == language and r.text.strip()), key=lambda r: r.uid
        )[:8]
    ]


def study(task: Task, settings: Execution, device: torch.device) -> dict[str, Any]:
    base = storage()
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    dev = load_partition(task, "dev", "research")
    sample = probes(task, dev)
    stage = "xlm_pooled" if task == "toxicity" else "student"
    inputs = {"dev_order": fingerprint([r.uid for r in dev])}
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        work = Path(tmp)
        linear, order, margins = Calibrated.load(task, settings.seed, "selected", work)
        if order != inputs["dev_order"]:
            raise ValueError("Wrong linear dev order")
        inputs.update(linear.inputs)
        results = {
            "selected": evaluate_edits(
                task,
                dev,
                linear.calibration.predict(margins),
                lambda rows: linear.probability([r.text for r in rows]),
                linear.policies,
                settings.seed,
            )
        }
        results["selected"]["explanations"] = explain_linear(linear, sample)
        print(json.dumps({"task": task, "checked": "selected"}), flush=True)
        run, receipt, payload = research_files(
            task, stage, settings.seed, work / stage, neural=True
        )
        inputs[stage] = run.key
        inputs[stage + "_receipt"] = fingerprint(receipt.model_dump())
        margins, _ = dev_scores(payload, dev)
        neural = Transformer.load(run, receipt, payload, device)
        results[stage] = evaluate_transformer(task, dev, neural, margins, settings.seed)
        results[stage]["explanations"] = explain_tokens(neural, sample)
        del neural
        gc.collect()
        torch.cuda.empty_cache()
        study_run = Run(
            task=task,
            stage="stress",
            mode="research",
            seed=settings.seed,
            source_code=code_hash(PROJECT),
            software=runtime_versions(),
            inputs=inputs,
            split=split_key(task),
            model_revisions=run.model_revisions,
            configuration={
                "edits": list(EDITS),
                "paired_group_bootstrap": REPEATS,
                "thresholds": "fixed_dev",
                "max_groups": MAX_GROUPS,
                "max_masks": MAX_MASKS,
                "probes_per_language": 8,
                "threads": settings.threads,
                "accelerator": torch.cuda.get_device_name(device),
            },
        )
        target = work / "stress.json"
        atomic(target, canonical(results))
        publish(base, study_run, {target.name: (target, "report")})
    metrics = {}
    intervals = {}
    for name, result in results.items():
        for kind in EDITS:
            for metric, effect in result[kind]["paired"]["macro"]["delta"].items():
                key = f"{name}.{kind}.{metric}"
                metrics[key] = effect["estimate"]
                intervals[key] = tuple(effect["ci95"]) if effect["ci95"] else None
    report = Report(
        run=study_run,
        device=f"cpu+{device}",
        wall_seconds=time.monotonic() - start,
        peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_vram_mib=torch.cuda.max_memory_allocated(device) / 2**20,
        parameters=study_run.configuration,
        metrics=metrics,
        intervals=intervals,
        failures=[],
    )
    record = log_report(base, report)
    save(base / "reports" / study_run.key / f"{record}.json", report)
    save(base / study_run.stage / task / "run.json", study_run)
    return {
        "task": task,
        "run": study_run.key,
        "record": record,
        "n": len(dev),
        "seconds": report.wall_seconds,
        "explanations": {name: info["explanations"] for name, info in results.items()},
        "delta_ap": {k: v for k, v in metrics.items() if k.endswith(".ap")},
    }


def stress(settings: Execution) -> None:
    probe("cuda", settings)
    device = select_device("cuda", settings.cuda_index)
    torch.set_num_threads(settings.threads)
    for task in TASKS:
        print(json.dumps(study(task, settings, device)), flush=True)
