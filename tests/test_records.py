from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from spamshield.records import Artifact, Receipt, Run, Source, fingerprint, sha
from spamshield.vault import PROJECT, publish, restore, validate_store


def example(path: Path) -> Run:
    return Run(
        task="sms",
        stage="roundtrip",
        mode="fixture",
        seed=42,
        source_code=fingerprint("code"),
        software={"python": "3.11"},
        configuration={"threads": 2},
        inputs={"sample": sha(path)},
        split=None,
        model_revisions={},
    )


def test_manifest_contract() -> None:
    source = Source(
        task="sms",
        name="neutral",
        authors="fixture",
        url="https://example.org",
        license="synthetic",
        retrieved=date(2026, 1, 1),
        revision="1",
        sha256="0" * 64,
        format="csv",
        changes=[],
        rows=2,
        purpose="primary",
        labels={"ham": 0, "spam": 1},
    )
    assert Source.model_validate_json(source.model_dump_json()) == source
    for changes in (
        {"schema_version": 2},
        {"sha256": "broken"},
        {"labels": {"spam": 1}},
        {"rows": 0},
    ):
        with pytest.raises(ValidationError):
            Source.model_validate({**source.model_dump(), **changes})


def test_invalidation(tmp_path: Path) -> None:
    sample = tmp_path / "test.txt"
    sample.write_text("fixture A")
    run = example(sample)
    assert example(sample).key == run.key
    for key, value in {
        "source_code": fingerprint("changed"),
        "software": {"python": "3.11.2"},
        "seed": 17,
        "mode": "development",
        "configuration": {"threads": 4},
        "model_revisions": {"test": "v2"},
        "split": fingerprint([1, 2]),
    }.items():
        assert Run.model_validate({**run.model_dump(), key: value}).key != run.key
    sample.write_text("fixture B")
    assert example(sample).key != run.key


def test_local_boundaries(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        validate_store(PROJECT / "local-store")
    (tmp_path / "linked").symlink_to(tmp_path / "another")
    for path in ["../outside", "/private", "linked", "./name", "", "missing"]:
        with pytest.raises(ValueError):
            Artifact.from_file(tmp_path, path, "fixture")


def test_dvc_transfer(tmp_path: Path) -> None:
    store = tmp_path / "store"
    sample = tmp_path / "fixture.json"
    sample.write_bytes(b'{"synthetic":true}')
    run = example(sample)
    receipt = publish(store, run, {"input.json": (sample, "fixture")})
    assert receipt == publish(store, run, {"input.json": (sample, "fixture")})
    fresh = tmp_path / "empty"
    payload = restore(store, run, receipt, fresh)
    assert (payload / "input.json").read_bytes() == sample.read_bytes()
    with pytest.raises(ValueError, match="Empty"):
        restore(store, run, receipt, fresh)
    # Replace the local copy without changing any linked storage object.
    (payload / "input.json").unlink()
    with pytest.raises(ValueError, match="Missing"):
        receipt.verify(payload)
    (payload / "input.json").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        receipt.verify(payload)
    sample.write_bytes(b'{"changed":true}')
    with pytest.raises(ValueError, match="Immutable"):
        publish(store, run, {"input.json": (sample, "fixture")})
    updated = example(sample)
    with pytest.raises(ValueError, match="Incompatible"):
        restore(store, updated, receipt, tmp_path / "other")
    with pytest.raises(ValueError, match="duplicate"):
        Receipt(key=run.key, artifacts=receipt.artifacts * 2)
