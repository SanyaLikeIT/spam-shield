import csv
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from spamshield.toxicity import (
    CSV_HEADER,
    MANIFEST,
    Comment,
    File,
    independent,
    inventory,
    read_textdetox,
    read_toxicchat,
)


def part() -> File:
    return inventory(None).textdetox.files[0].model_copy(update={"rows": 2})


def test_valid_partitions(tmp_path: Path) -> None:
    catalogue = inventory(None)
    assert {p.language for p in catalogue.textdetox.files} == {"en", "es", "de"}
    for f in catalogue.textdetox.files:
        path = tmp_path / f.name
        pq.write_table(pa.table({"text": ["quiet", "Mañana\nam Fluss"], "toxic": [0, 1]}), path)
        rows = read_textdetox(path, f.model_copy(update={"rows": 2}))
        assert rows[1] == Comment(2, f.language, f.language, "Mañana\nam Fluss", 1)


@pytest.mark.parametrize(
    "data",
    [
        {"text": ["A", "B"], "offensive": [0, 1]},
        {"text": ["A", "B"], "toxic": [0, 1], "hate": [0, 1]},
        {"text": [None, "B"], "toxic": [0, 1]},
        {"text": [" ", "B"], "toxic": [0, 1]},
        {"text": ["A", "B"], "toxic": [0, None]},
        {"text": ["A", "B"], "toxic": [0, -1]},
        {"text": ["A", "B"], "toxic": [1, 1]},
        {"text": ["A", "B"], "toxic": [True, False]},
        {"text": ["A", "B"], "toxic": [0.0, 0.5]},
        {"text": ["A", "B"], "toxic": ["0", "1"]},
    ],
)
def test_bad_textdetox(tmp_path: Path, data: dict[str, list[object]]) -> None:
    path = tmp_path / "test.parquet"
    pq.write_table(pa.table(data), path)
    with pytest.raises(ValueError):
        read_textdetox(path, part())


def test_local_manifest_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="manifest"):
        inventory(tmp_path)
    local = tmp_path / MANIFEST.name
    local.write_bytes(MANIFEST.read_bytes())
    assert inventory(tmp_path) == inventory(None)
    for field, value in [("language", "ru"), ("split", "train"), ("sha256", "1" * 64)]:
        data = json.loads(MANIFEST.read_text())
        data["textdetox"]["files"][0][field] = value
        local.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            inventory(tmp_path)
    data = json.loads(MANIFEST.read_text())
    data["toxicchat"]["revision"] = "0" * 40
    local.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="provenance"):
        inventory(tmp_path)


def test_toxicchat_uses_only_prompts_and_official_target(tmp_path: Path) -> None:
    spec = inventory(None).toxicchat.files[0].model_copy(update={"rows": 2})
    path = tmp_path / spec.name
    rows = [
        ["a", "First,\nline", "ignored", "True", "0", "1", "ignored"],
        ["b", "Second", "ignored", "False", "1", "0", "ignored"],
    ]

    def write(data: list[list[str]]) -> None:
        with path.open("w", newline="") as stream:
            csv.writer(stream).writerows([CSV_HEADER, *data])

    write(rows)
    assert read_toxicchat(path, spec) == [
        Comment(1, "en", "test", "First,\nline", 0),
        Comment(2, "en", "test", "Second", 1),
    ]
    with pytest.raises(ValueError):
        read_toxicchat(path, spec.model_copy(update={"split": "train"}))
    for field, value in [(0, "a"), (1, ""), (4, ""), (4, "0.5"), (4, "toxic")]:
        changed = rows[1].copy()
        changed[field] = value
        write([rows[0], changed])
        with pytest.raises(ValueError):
            read_toxicchat(path, spec)
    path.write_text("text,jailbreaking\nexample,0\n")
    with pytest.raises(ValueError, match="schema"):
        read_toxicchat(path, spec)


def test_exclude_across_all_languages_and_preserve_test_indices() -> None:
    primary = [Comment(1, "de", "de", "Straße", 0)]
    external = [
        Comment(1, "en", "test", "STRASSE!", 1),
        Comment(2, "en", "test", "Sky", 0),
        Comment(3, "en", "test", "Cloud", 1),
    ]
    result, audit = independent(primary, external)
    assert result == external[1:]
    assert audit["exact_matches"] == 0 and audit["normalized_matches_including_exact"] == 1
    with pytest.raises(ValueError, match="external classes"):
        independent(primary, external[:-1])
