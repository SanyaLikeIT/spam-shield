"""Read labeled mail archives as streams. Archive names never enter model text."""

import hashlib
import re
import tarfile
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from .acquire import acquire
from .ingestion import MIN_DISTANCE, english_filter, log_ingest
from .mailtext import MAX_MESSAGE, parse_mail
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

MANIFEST = PROJECT / "configs/sources/email.json"
LANGUAGE_CHARS = 1000


class Part(Record):
    url: str = Field(pattern=r"^https://")
    sha256: Digest
    bytes: int = Field(gt=0, le=128 * 1024 * 1024)
    rows: int = Field(gt=0)
    label: Literal["ham", "spam"]
    quarantine: bool

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


class Collection(Source):
    lineage: str
    references: list[str]
    archives: list[Part]

    @model_validator(mode="after")
    def check_parts(self) -> Self:
        parts = [p.model_dump(exclude={"schema_version"}) for p in self.archives]
        if self.sha256 != fingerprint(parts) or self.rows != sum(p.rows for p in self.archives):
            raise ValueError("Mail inventory mismatch")
        if self.task != "email" or self.labels != {"ham": 0, "spam": 1}:
            raise ValueError("Unexpected mail labels")
        for part in self.archives:
            if not part.url.startswith(self.url) or not re.fullmatch(
                r"[\w-]+\.tar\.(?:gz|bz2)", part.filename
            ):
                raise ValueError("Unexpected mail source")
            if part.quarantine != (part.filename == "SH.tar.gz"):
                raise ValueError("The shared SH archive must stay isolated")
            if self.purpose == "primary":
                expected = f"{self.url}raw/{part.label}/{part.filename}"
                if part.url != expected:
                    raise ValueError("Invalid Enron-Spam label")
            elif not re.fullmatch(
                r"(?:20030228_(?:easy_ham(?:_2)?|hard_ham|spam)|20050311_spam_2)\.tar\.bz2",
                part.filename,
            ) or ("ham" in part.filename) != (part.label == "ham"):
                raise ValueError("Invalid SpamAssassin release or label")
        return self


class Catalogue(Record):
    enron: Collection
    apache: Collection

    @model_validator(mode="after")
    def check_roles(self) -> Self:
        if (self.enron.purpose, self.apache.purpose) != ("primary", "external"):
            raise ValueError("Unexpected email roles")
        parts = self.enron.archives + self.apache.archives
        if len({p.filename for p in parts}) != len(parts):
            raise ValueError("Duplicate mail archive")
        return self


def messages(path: Path, part: Part) -> Iterator[bytes]:
    if path.stat().st_size != part.bytes or sha(path) != part.sha256:
        raise ValueError("Mail archive checksum mismatch")
    n = 0
    with tarfile.open(path, "r|*") as archive:
        for member in archive:
            if member.isdir():
                continue
            if not member.isfile() or member.size > MAX_MESSAGE or member.size < 0:
                raise ValueError("Unsupported mail archive entry")
            if part.filename.endswith(".bz2"):
                name = Path(member.name).name
                if name == "cmds":
                    continue
                if not re.fullmatch(r"\d+\.[0-9a-f]{32}", name):
                    raise ValueError("Unexpected mail member")
            stream = archive.extractfile(member)
            if stream is None or n >= part.rows:
                raise ValueError("Invalid mail inventory")
            n += 1
            with stream:
                yield stream.read(MAX_MESSAGE + 1)
    if n != part.rows:
        raise ValueError("Missing mail records")


def prepare(catalogue: Catalogue, work: Path, english: Callable[[str], bool]) -> dict[str, int]:
    primary: set[bytes] = set()
    shared: set[bytes] = set()
    audit: dict[str, int] = {}
    for name, source in [("enron", catalogue.enron), ("apache", catalogue.apache)]:
        counts: Counter[str] = Counter()
        if source.purpose == "external":
            counts["matches_primary"] = 0
        with (work / f"{name}.jsonl").open("xb") as out:
            for part in source.archives:
                for raw in messages(work / part.filename, part):
                    counts["raw"] += 1
                    digest = hashlib.sha256(raw).digest()
                    if part.quarantine:
                        shared.add(digest)
                        counts["quarantined"] += 1
                        continue
                    if source.purpose == "primary":
                        primary.add(digest)
                    else:
                        counts["matches_quarantined"] += int(digest in shared)
                        if digest in primary:
                            counts["matches_primary"] += 1
                            continue
                    mail = parse_mail(raw)
                    counts["mime_defects"] += int(mail.damaged)
                    counts["missing_body"] += int(not mail.body)
                    if not mail.text:
                        counts["empty"] += 1
                        continue
                    if not english(mail.text[:LANGUAGE_CHARS]):
                        counts["language_excluded"] += 1
                        continue
                    counts[part.label] += 1
                    record = {
                        "row": counts["raw"],
                        "text": mail.text,
                        "subject": mail.subject,
                        "thread_links": mail.thread_links,
                        "label": source.labels[part.label],
                    }
                    out.write(canonical(record) + b"\n")
        if not counts["ham"] or not counts["spam"]:
            raise ValueError("An English mail class is missing")
        audit.update({f"{name}_{key}": value for key, value in counts.items()})
    return audit


def ingest(settings: Execution, local: Path | None) -> dict[str, str | int]:
    start = time.monotonic()
    base = storage()
    validate_store(base)
    catalogue = Catalogue.model_validate_json(MANIFEST.read_bytes())
    parts = catalogue.enron.archives + catalogue.apache.archives
    spec = Run(
        task="email",
        stage="ingest-email",
        mode="research",
        seed=settings.seed,
        source_code=code_hash(PROJECT),
        software=runtime_versions(),
        configuration={
            "manifest": sha(MANIFEST),
            "lingua_min_distance": MIN_DISTANCE,
            "language_chars": LANGUAGE_CHARS,
        },
        inputs={p.filename: p.sha256 for p in parts},
        split=None,
        model_revisions={},
    )
    files: dict[str, tuple[Path, Kind]] = {"sources.json": (MANIFEST, "configuration")}
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        work = Path(tmp)
        for part in parts:
            path = work / part.filename
            acquire(
                part.url, path, part.sha256, part.bytes, local / part.filename if local else None
            )
            files[part.filename] = (path, "source")
        audit = prepare(catalogue, work, english_filter())
        for name in ("enron.jsonl", "apache.jsonl"):
            files[name] = (work / name, "dataset")
        atomic(work / "audit.json", canonical(audit) + b"\n")
        files["audit.json"] = (work / "audit.json", "report")
        publish(base, spec, files)
    return log_ingest(base, spec, start, audit)
