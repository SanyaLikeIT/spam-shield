"""Measure right truncation inside authenticated train partitions."""

import json
import resource
import time
from typing import Any

from .backbones import BERT, DISTIL, ROBERTA, XLM, snapshot, specification, tokenizer
from .batches import LENGTHS, truncation
from .partitions import TASKS, load_partition, split_key
from .records import Report, Run, atomic, canonical, code_hash, fingerprint, runtime_versions, save
from .settings import Execution
from .tracking import log_report
from .vault import PROJECT, publish, storage, validate_store


def measure(settings: Execution, download: bool) -> None:
    base = storage()
    validate_store(base)
    models = {"sms": [BERT, DISTIL, ROBERTA], "email": [DISTIL], "toxicity": [XLM]}
    limits = [128, 192, 256, 384, 512]
    for task in TASKS:
        started = time.monotonic()
        rows = load_partition(task, "train", "development")
        names = models[task]
        run = Run(
            task=task,
            stage="lengths",
            mode="development",
            seed=settings.seed,
            source_code=code_hash(PROJECT),
            software=runtime_versions(),
            configuration={
                "limits": list(limits),
                "length": LENGTHS[task],
                "threads": settings.threads,
            },
            inputs={n: fingerprint(specification(n).model_dump()) for n in names},
            split=split_key(task),
            model_revisions={n: specification(n).revision for n in names},
        )
        results: dict[str, Any] = {}
        metrics: dict[str, float | None] = {}
        for name in names:
            snapshot(name, weights=False, download=download)
            tok = tokenizer(name)
            counts = truncation(tok, rows, limits)
            results[name] = {"all": counts}
            metrics[name + ".truncated"] = counts["truncated"][str(LENGTHS[task])]
            if task == "toxicity":
                for language in ("en", "es", "de"):
                    results[name][language] = truncation(
                        tok, [r for r in rows if r.language == language], limits
                    )
            del tok
        folder = base / "lengths" / run.key
        atomic(folder / "lengths.json", canonical(results))
        publish(base, run, {"lengths.json": (folder / "lengths.json", "report")})
        report = Report(
            run=run,
            device="cpu",
            wall_seconds=time.monotonic() - started,
            peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            peak_vram_mib=None,
            parameters=run.configuration,
            metrics=metrics,
            intervals={},
            failures=[],
        )
        record = log_report(base, report)
        save(base / "reports" / run.key / f"{record}.json", report)
        save(base / "lengths" / task / "run.json", run)
        print(
            json.dumps({"task": task, "run": run.key, "record": record, "lengths": results}),
            flush=True,
        )
