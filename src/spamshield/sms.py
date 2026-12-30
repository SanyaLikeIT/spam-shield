"""Local SMS ingestion and overlap checks. No texts leave the private store."""

import csv
import hashlib
import io
import re
import resource
import tempfile
import time
import unicodedata
import zipfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple, Self

from lingua import Language, LanguageDetectorBuilder
from pydantic import Field, model_validator

from .acquire import acquire
from .records import (
    Digest,
    Record,
    Report,
    Run,
    Source,
    atomic,
    canonical,
    code_hash,
    runtime_versions,
    save,
    sha,
)
from .settings import Execution
from .tracking import log_report
from .vault import PROJECT, Kind, publish, storage, validate_store

MANIFEST = PROJECT / "configs/sources/sms.json"
LABELS = {"ham": 0, "spam": 1}
MIN_DISTANCE = 0.25


class Archive(Source):
    download: str = Field(pattern="^https://")
    member: str
    member_sha256: Digest
    lineage: str
    references: list[str]


class Catalogue(Record):
    uci: Archive
    india: Archive
    rejected: list[dict[str, str]]

    @model_validator(mode="after")
    def check_roles(self) -> Self:
        if (self.uci.purpose, self.india.purpose) != ("primary", "external"):
            raise ValueError("Unexpected SMS roles")
        if any(s.task != "sms" or s.labels != LABELS for s in (self.uci, self.india)):
            raise ValueError("Unexpected SMS labels")
        return self


class Message(NamedTuple):
    row: int
    text: str
    label: int


def _record(row: int, text: str, label: str) -> Message:
    if label not in LABELS or not text.strip() or "\x00" in text:
        raise ValueError(f"Invalid SMS label or text at record {row}")
    return Message(row, text, LABELS[label])


def parse_uci(data: bytes) -> list[Message]:
    messages = []
    for row, line in enumerate(io.BytesIO(data), 1):
        content = line.removesuffix(b"\n").removesuffix(b"\r").decode("utf-8")
        label, separator, text = content.partition("\t")
        if not separator:
            raise ValueError(f"Missing tab at record {row}")
        messages.append(_record(row, text, label))
    if not messages:
        raise ValueError("Empty UCI file")
    return messages


def parse_india(data: bytes) -> list[Message]:
    rows = csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
    messages = []
    try:
        if next(rows, []) != ["Msg", "Label"]:
            raise ValueError("Unexpected SMS CSV header")
        for row, fields in enumerate(rows, 1):
            if len(fields) != 2:
                raise ValueError(f"Expected two CSV fields at record {row}")
            messages.append(_record(row, *fields))
    except csv.Error:
        raise ValueError("Malformed SMS CSV") from None
    if not messages:
        raise ValueError("Empty SMS CSV")
    return messages


def read_archive(path: Path, source: Archive) -> list[Message]:
    if sha(path) != source.sha256:
        raise ValueError("Wrong SMS archive")
    try:
        with zipfile.ZipFile(path) as archive:
            if archive.namelist().count(source.member) != 1:
                raise ValueError("Missing or repeated SMS member")
            with archive.open(source.member) as stream:
                raw = stream.read(1024 * 1024 + 1)
    except zipfile.BadZipFile:
        raise ValueError("Corrupt SMS ZIP") from None
    if len(raw) > 1024 * 1024 or hashlib.sha256(raw).hexdigest() != source.member_sha256:
        raise ValueError("Unexpected SMS member bytes")
    messages = (parse_uci if source.purpose == "primary" else parse_india)(raw)
    if len(messages) != source.rows or {m.label for m in messages} != {0, 1}:
        raise ValueError("Unexpected SMS volume or missing class")
    return messages


def _normalized(text: str) -> str:
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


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


def screen(
    primary: list[Message], external: list[Message], english: Callable[[str], bool]
) -> tuple[list[Message], dict[str, int]]:
    raw = {item.text for item in primary}
    keys = {_normalized(text) for text in raw}
    retained = []
    matched_lengths = []
    for item in external:
        key = _normalized(item.text)
        if key in keys:
            matched_lengths.append(len(key))
        elif english(item.text):
            retained.append(item)
    counts = Counter(item.label for item in retained)
    if set(counts) != {0, 1}:
        raise ValueError("Need both classes in independent English SMS")
    return retained, {
        "primary_rows": len(primary),
        "external_rows": len(external),
        "exact_matches": sum(m.text in raw for m in external),
        "normalized_matches_including_exact": len(matched_lengths),
        "max_normalized_match_length": max(matched_lengths, default=0),
        "excluded_by_language": len(external) - len(matched_lengths) - len(retained),
        "retained_ham": counts[0],
        "retained_spam": counts[1],
    }


def ingest(settings: Execution, local: Path | None) -> dict[str, str | int]:
    start = time.monotonic()
    base = storage()
    validate_store(base)
    catalogue = Catalogue.model_validate_json(MANIFEST.read_bytes())
    spec = Run(
        task="sms",
        stage="ingest-sms",
        mode="research",
        seed=settings.seed,
        source_code=code_hash(PROJECT),
        software=runtime_versions(),
        configuration={"manifest": sha(MANIFEST), "lingua_min_distance": MIN_DISTANCE},
        inputs={"uci": catalogue.uci.sha256, "india": catalogue.india.sha256},
        split=None,
        model_revisions={},
    )
    files: dict[str, tuple[Path, Kind]] = {"sources.json": (MANIFEST, "configuration")}
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        work = Path(tmp)
        corpora = {}
        for name, source in [("uci", catalogue.uci), ("india", catalogue.india)]:
            path = work / f"{name}.zip"
            acquire(
                source.download,
                path,
                source.sha256,
                1024 * 1024,
                local / path.name if local else None,
            )
            files[path.name] = (path, "source")
            corpora[name] = read_archive(path, source)
        corpora["india"], audit = screen(corpora["uci"], corpora["india"], english_filter())
        for name, rows in corpora.items():
            dataset = work / f"{name}.jsonl"
            atomic(dataset, b"".join(canonical(item._asdict()) + b"\n" for item in rows))
            files[dataset.name] = (dataset, "dataset")
        atomic(work / "audit.json", canonical(audit) + b"\n")
        files["audit.json"] = (work / "audit.json", "report")
        publish(base, spec, files)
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
    save(base / "sources" / "sms" / "run.json", spec)
    return {"run": spec.key, "mlflow": record, **audit}
