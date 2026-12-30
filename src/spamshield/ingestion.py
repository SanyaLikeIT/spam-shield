"""Shared language screening and aggregate ingestion records."""

import re
import resource
import time
from collections.abc import Callable
from pathlib import Path

from lingua import Language, LanguageDetectorBuilder

from .records import Report, Run, save
from .tracking import log_report

MIN_DISTANCE = 0.25


def english_filter() -> Callable[[str], bool]:
    detector = (
        LanguageDetectorBuilder.from_all_languages()
        .with_minimum_relative_distance(MIN_DISTANCE)
        .build()
    )

    def accepts(text: str) -> bool:
        cleaned = re.sub(r"(?i)\S*(?:https?://|www\.|@)\S*", " ", text)
        return (
            len(re.findall(r"[a-zA-Z]{2,}", cleaned)) >= 4
            and detector.detect_language_of(cleaned) == Language.ENGLISH
        )

    return accepts


def log_ingest(
    base: Path, spec: Run, start: float, audit: dict[str, int], *, category: str = "sources"
) -> dict[str, str | int]:
    report = Report(
        run=spec,
        device="cpu",
        wall_seconds=time.monotonic() - start,
        peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_vram_mib=None,
        parameters=spec.configuration,
        metrics={k: float(v) for k, v in audit.items()},
        intervals={},
        failures=[],
    )
    record = log_report(base, report)
    save(base / "reports" / spec.key / (record + ".json"), report)
    save(base / category / spec.task / "run.json", spec)
    return {"run": spec.key, "mlflow": record, **audit}
