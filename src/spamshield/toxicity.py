"""Pinned multilingual toxicity data and a separate English prompt evaluation."""

import csv
import re
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Literal, NamedTuple, Self

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import Field, model_validator

from .acquire import acquire
from .ingestion import log_ingest
from .records import (
    Digest,
    Record,
    Run,
    Source,
    atomic,
    canonical,
    code_hash,
    fingerprint,
    runtime_versions,
    sha,
)
from .settings import Execution
from .vault import PROJECT, Kind, publish, storage, validate_store

MANIFEST = PROJECT / "configs/sources/toxicity.json"
Language = Literal["en", "es", "de"]
LANGUAGES = {"en", "es", "de"}
CSV_HEADER = [
    "conv_id",
    "user_input",
    "model_output",
    "human_annotation",
    "toxicity",
    "jailbreaking",
    "openai_moderation",
]


class File(Record):
    path: str
    sha256: Digest
    language: Language
    split: str
    rows: int = Field(gt=0)

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]


class Corpus(Source):
    files: list[File]
    lineage: str
    references: list[str]

    @model_validator(mode="after")
    def check_inventory(self) -> Self:
        if self.task != "toxicity" or self.labels != {"non_toxic": 0, "toxic": 1}:
            raise ValueError("Invalid toxicity label map")
        if not re.fullmatch(r"[a-f0-9]{40}", self.revision):
            raise ValueError("Expected a pinned revision")
        if self.rows != sum(f.rows for f in self.files) or self.sha256 != fingerprint(
            [f.model_dump(exclude={"schema_version"}) for f in self.files]
        ):
            raise ValueError("Invalid toxicity inventory")
        return self


class Origin(Record):
    sources: list[str]
    terms: str


class Catalogue(Record):
    textdetox: Corpus
    toxicchat: Corpus
    upstream: dict[Language, Origin]

    @model_validator(mode="after")
    def check_roles(self) -> Self:
        if (self.textdetox.purpose, self.toxicchat.purpose) != ("primary", "external"):
            raise ValueError("Invalid toxicity roles")
        files = self.textdetox.files
        if (
            set(self.upstream) != LANGUAGES
            or len(files) != 3
            or {f.language for f in files} != LANGUAGES
        ):
            raise ValueError("Expected three language partitions")
        for f in files:
            if f.split != f.language or f.path != f"data/{f.language}-00000-of-00001.parquet":
                raise ValueError("Expected official language partitions")
        if [(f.language, f.split, f.path) for f in self.toxicchat.files] != [
            ("en", "test", "data/0124/toxic-chat_annotation_test.csv")
        ]:
            raise ValueError("Expected official ToxicChat 0124 English test only")
        return self


class Comment(NamedTuple):
    row: int
    language: Language
    split: str
    text: str
    label: int


def _comment(row: int, file: File, text: object, label: object) -> Comment:
    if not isinstance(text, str) or not text.strip() or "\x00" in text:
        raise ValueError(f"Missing toxicity text at record {row}")
    if type(label) is not int or label not in {0, 1}:
        raise ValueError(f"Invalid toxicity label at record {row}")
    return Comment(row, file.language, file.split, text, label)


def _checked(rows: list[Comment], file: File) -> list[Comment]:
    if len(rows) != file.rows or {row.label for row in rows} != {0, 1}:
        raise ValueError("Unexpected volume or missing toxicity class")
    return rows


def read_textdetox(path: Path, file: File) -> list[Comment]:
    if file.language != file.split or file.language not in LANGUAGES:
        raise ValueError("Invalid language partition")
    expected = pa.schema([("text", pa.string()), ("toxic", pa.int64())])
    with pq.ParquetFile(
        path, arrow_extensions_enabled=False, page_checksum_verification=True
    ) as reader:
        if not reader.schema_arrow.equals(expected) or reader.metadata.num_rows != file.rows:
            raise ValueError("Invalid TextDetox schema or row count")
        table = reader.read(use_threads=False)
    return _checked(
        [
            _comment(i, file, text, label)
            for i, (text, label) in enumerate(
                zip(table["text"].to_pylist(), table["toxic"].to_pylist(), strict=True), 1
            )
        ],
        file,
    )


def read_toxicchat(path: Path, file: File) -> list[Comment]:
    if (file.language, file.split) != ("en", "test"):
        raise ValueError("Unexpected external partition")
    rows = []
    seen = set()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            if next(reader, []) != CSV_HEADER:
                raise ValueError("Invalid ToxicChat schema")
            for row, fields in enumerate(reader, 1):
                if len(fields) != len(CSV_HEADER) or fields[4] not in {"0", "1"}:
                    raise ValueError(f"Invalid ToxicChat record {row}")
                if not fields[0].strip() or fields[0] in seen:
                    raise ValueError(f"Missing or repeated identifier at record {row}")
                seen.add(fields[0])
                rows.append(_comment(row, file, fields[1], int(fields[4])))
        except csv.Error:
            raise ValueError("Malformed ToxicChat CSV") from None
    return _checked(rows, file)


def _normalized(text: str) -> str:
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def independent(
    primary: list[Comment], external: list[Comment]
) -> tuple[list[Comment], dict[str, int]]:
    raw = {x.text for x in primary}
    keys = {_normalized(text) for text in raw}
    retained = [x for x in external if _normalized(x.text) not in keys]
    if {r.label for r in retained} != {0, 1}:
        raise ValueError("Both external classes required after overlap removal")
    return retained, {
        "external_rows": len(external),
        "external_retained": len(retained),
        "exact_matches": sum(x.text in raw for x in external),
        "normalized_matches_including_exact": len(external) - len(retained),
    }


def inventory(local: Path | None) -> Catalogue:
    catalogue = Catalogue.model_validate_json(MANIFEST.read_bytes())
    if local is not None:
        path = local / MANIFEST.name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 100_000:
            raise ValueError("Missing or invalid local toxicity manifest")
        if Catalogue.model_validate_json(path.read_bytes()) != catalogue:
            raise ValueError("Source provenance differs from pinned catalogue")
    return catalogue


def ingest(settings: Execution, local: Path | None) -> dict[str, str | int]:
    start = time.monotonic()
    base = storage()
    validate_store(base)
    catalogue = inventory(local)
    sources = [catalogue.textdetox, catalogue.toxicchat]
    spec = Run(
        task="toxicity",
        stage="ingest-toxicity",
        mode="research",
        seed=settings.seed,
        source_code=code_hash(PROJECT),
        software=runtime_versions(),
        configuration={"manifest": sha(MANIFEST)},
        inputs={part.name: part.sha256 for source in sources for part in source.files},
        split=None,
        model_revisions={},
    )
    files: dict[str, tuple[Path, Kind]] = {"sources.json": (MANIFEST, "configuration")}
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        work = Path(tmp)
        primary = []
        external = []
        for source in sources:
            for part in source.files:
                path = work / part.name
                url = f"{source.url}/resolve/{source.revision}/{part.path}"
                acquire(
                    url, path, part.sha256, 12 * 1024 * 1024, local / part.name if local else None
                )
                files[part.name] = (path, "source")
                if source.purpose == "primary":
                    primary.extend(read_textdetox(path, part))
                else:
                    external.extend(read_toxicchat(path, part))
        retained, audit = independent(primary, external)
        counts = Counter(f"{r.language}_label_{r.label}" for r in primary)
        audit.update(counts)
        for name, rows in [("textdetox", primary), ("toxicchat", retained)]:
            dataset = work / f"{name}.jsonl"
            atomic(dataset, b"".join(canonical(item._asdict()) + b"\n" for item in rows))
            files[dataset.name] = (dataset, "dataset")
        atomic(work / "audit.json", canonical(audit) + b"\n")
        files["audit.json"] = (work / "audit.json", "report")
        publish(base, spec, files)
    return log_ingest(base, spec, start, audit)
