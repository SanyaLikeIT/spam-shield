import json
from pathlib import Path
from typing import Any

import pytest

from spamshield import reporting
from spamshield.freeze import LOCK, expected, read_freeze
from spamshield.partitions import TASKS
from spamshield.records import sha
from spamshield.vault import PROJECT


def test_public_export_is_complete_and_anonymous() -> None:
    lock = read_freeze(LOCK)
    reports = reporting.public_data()
    assert [r["task"] for r in reports] == list(TASKS)

    def inspect(value: Any) -> None:
        if isinstance(value, dict):
            assert not {
                "text",
                "uid",
                "row_id",
                "messages",
                "logits",
                "tokens",
                "attachments",
                "predictions",
                "labels",
            }.intersection(value)
            for item in value.values():
                inspect(item)
        elif isinstance(value, list):
            for item in value:
                inspect(item)

    for task, record in zip(TASKS, reports, strict=True):
        inspect(record)
        assert not record["repeat"] and record["freeze"] == sha(LOCK)
        assert set(record["versions"]) == set(lock["tasks"][task]["models"])
        for part, models in record["populations"].items():
            assert set(models) == expected(task)
            assert len(record["paired"][part]) == len(lock["tasks"][task]["pairs"])
            for profile, slices in models.items():
                for lang, s in slices.items():
                    assert s["intervals"]["ap"]["ci95"] and s["intervals"]["brier"]["ci95"]
                    if lang == "macro":
                        continue
                    assert len(s["bins"]) == 10 and len(s["projected"]) == 3
                    assert s["errors"][0]["n"] <= s["n"]
                    if task == "toxicity":
                        assert s["flags"] is s["missed_spam"] is None
                    if profile == "selected.cpu" and lang == "en":
                        assert s["review"] + s["combined_fn"] <= s["n"]
        for stress in record["edits"].values():
            assert set(stress) == set(lock["plan"]["edits"])
            assert stress["unicode"]["paired"]["pooled"]["delta"]["ap"]["ci95"]


def test_reject_swapped_test_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for path in [*reporting.files(), reporting.PUBLIC / "manifest.json"]:
        target = tmp_path / path.relative_to(PROJECT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    for name in ("LOCK", "PUBLIC", "TEST", "TEST_PIN", "DEV"):
        monkeypatch.setattr(
            reporting, name, tmp_path / getattr(reporting, name).relative_to(PROJECT)
        )
    monkeypatch.setattr(reporting, "PROJECT", tmp_path)
    assert reporting.digests() == reporting.read(reporting.PUBLIC / "manifest.json")
    reporting.TEST.write_bytes(reporting.TEST.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest"):
        reporting.public_data()


def test_reject_lossy_intervals_and_bins() -> None:
    base = json.loads((reporting.PUBLIC / "sms/results.json").read_bytes())
    original = base["populations"]["test"]["selected.cpu"]["en"]
    for field, replacement in (
        ("bins", original["bins"][:-1]),
        ("intervals", {}),
        ("tp", [0] * 101),
    ):
        with pytest.raises(ValueError):
            reporting.validate_slice({**original, field: replacement}, original["n"], 1000)


def test_replay_does_not_replace_first_evaluation() -> None:
    with pytest.raises(ValueError, match="Replays"):
        reporting.export([{"repeat": True}])
