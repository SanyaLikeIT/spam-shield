"""Matched English transfer and multilingual supervision on toxicity dev."""

import hashlib
import json
import resource
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from .backbones import XLM
from .batches import inner_split
from .calibration import Values, evaluate
from .classic import language_ap
from .diagnostics import probe, select_device
from .engine import Plan, prepare
from .finetune import fit
from .partitions import Example, load_partition, serialize, split_key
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
)
from .settings import Execution
from .tracking import log_report
from .transformer import MULTILINGUAL, Transformer, compatible, languages
from .vault import PROJECT, publish, restore, storage


def train_xlm(
    settings: Execution, mode: Literal["english", "pooled"], resume: bool, download: bool
) -> dict[str, Any]:
    if mode not in {"english", "pooled"}:
        raise ValueError("Invalid training languages")
    plan = Plan(task="toxicity", name=XLM, profile="research", epochs=2, interval=300)
    job = prepare(settings, plan, download, english_only=mode == "english")
    return fit(job, "xlm_" + mode, resume)


def ranking(rows: list[Example], scores: Values) -> dict[str, float]:
    per_language = language_ap(rows, scores)
    if set(per_language) != set(languages("toxicity")):
        raise ValueError("Expected three evaluation languages")
    return {
        **per_language,
        "macro": float(np.mean(list(per_language.values()))),
        "pooled": float(average_precision_score([r.label for r in rows], scores)),
    }


def restore_source(stage: str, seed: int, work: Path) -> tuple[Run, Receipt, Path]:
    base = storage()
    directory = base / stage / "toxicity"
    if stage != "minilm":
        directory /= "research"
    run = Run.model_validate_json((directory / "run.json").read_bytes())
    if (
        run.task != "toxicity"
        or run.seed != seed
        or run.stage != stage
        or run.mode != "research"
        or run.split != split_key("toxicity")
    ):
        raise ValueError("Incompatible toxicity experiment")
    if stage != "minilm":
        compatible(run, "toxicity", stage)
    receipt = Receipt.model_validate_json((base / "index" / run.key / "receipt.json").read_bytes())
    return run, receipt, restore(base, run, receipt, work)


def verify_replay(
    run: Run,
    receipt: Receipt,
    payload: Path,
    device: torch.device,
    dev: list[Example],
    expected: Values,
    stats: dict[str, Any],
) -> None:
    model = Transformer.load(run, receipt, payload, device)
    first = model.score(dev)
    second = model.score(dev)
    np.testing.assert_array_equal(first, expected)
    np.testing.assert_array_equal(first, second)
    probabilities = model.calibration.predict(first)
    for language in languages("toxicity"):
        ix = [i for i, r in enumerate(dev) if r.language == language]
        y = np.asarray([dev[i].label for i in ix], dtype=np.float64)
        if (
            evaluate(model.policy_for(language), y, probabilities[ix])
            != stats["languages"][language]["dev"]
        ):
            raise ValueError("Decision drift after reload")


def compare(settings: Execution) -> dict[str, Any]:
    started = time.monotonic()
    info = probe("cuda", settings)
    device = select_device("cuda", settings.cuda_index)
    torch.cuda.reset_peak_memory_stats(device)
    train = load_partition("toxicity", "train", "research")
    inner = inner_split(train, settings.seed, pilot=False)
    dev = load_partition("toxicity", "dev", "research")
    expected = fingerprint([r.uid for r in dev])
    inputs = {"dev_order": expected}
    results = {}
    revisions = {}
    base = storage()
    for stage in ("minilm", *MULTILINGUAL):
        with tempfile.TemporaryDirectory(dir=base) as temp:
            run, receipt, payload = restore_source(stage, settings.seed, Path(temp))
            inputs[stage] = run.key
            inputs[stage + "_receipt"] = fingerprint(receipt.model_dump())
            revisions.update(run.model_revisions)
            data = json.loads((payload / "dev.json").read_bytes())
            stats = json.loads((payload / "comparison.json").read_bytes())
            if data["order"] != expected:
                raise ValueError("Inconsistent dev rows")
            models = stats if stage == "minilm" else {stage: stats}
            for name, entry in models.items():
                margins = data["margins"][name] if stage == "minilm" else data["margins"]
                scores = np.asarray(margins, dtype=np.float64)
                values = ranking(dev, scores)
                group = inner.english() if name.endswith("_english") else inner
                if (
                    values != entry["ap"]
                    or entry["dev_order"] != expected
                    or entry["calibration_order"] != fingerprint([r.uid for r in group.calibration])
                ):
                    raise ValueError("Unmatched language metrics or calibration groups")
                if stage == "minilm":
                    if entry["training"] != fingerprint([r.uid for r in group.train]):
                        raise ValueError("Unmatched baseline training groups")
                else:
                    for part, rows in [("training", group.train), ("validation", group.validation)]:
                        if run.inputs[part] != hashlib.sha256(serialize(rows)).hexdigest():
                            raise ValueError("Unmatched training or validation groups")
                    verify_replay(run, receipt, payload, device, dev, scores, entry)
                    torch.cuda.empty_cache()
                results[name] = {
                    "ap": values,
                    "regime": {language: v["regime"] for language, v in entry["languages"].items()},
                }
    if set(results) != {
        f"{family}_{mode}" for family in ("xlm", "minilm", "char") for mode in ("english", "pooled")
    }:
        raise ValueError("Incomplete multilingual comparison")
    study = Run(
        task="toxicity",
        stage="multilingual",
        mode="research",
        seed=settings.seed,
        source_code=code_hash(PROJECT),
        software=runtime_versions(),
        inputs=inputs,
        configuration={"languages": list(languages("toxicity")), "gpu": info["gpu"], "replays": 2},
        split=split_key("toxicity"),
        model_revisions=revisions,
    )
    target = base / "multilingual" / study.key / "comparison.json"
    atomic(target, canonical(results))
    publish(base, study, {target.name: (target, "report")})
    report = Report(
        run=study,
        device=str(device),
        wall_seconds=time.monotonic() - started,
        peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_vram_mib=torch.cuda.max_memory_allocated(device) / 2**20,
        parameters=study.configuration,
        metrics={
            f"{name}.ap.{key}": v for name, res in results.items() for key, v in res["ap"].items()
        },
        intervals={},
        failures=[],
    )
    record = log_report(base, report)
    save(base / "reports" / study.key / f"{record}.json", report)
    save(base / study.stage / "run.json", study)
    return {"run": study.key, "record": record, "dev_ap": {k: r["ap"] for k, r in results.items()}}
