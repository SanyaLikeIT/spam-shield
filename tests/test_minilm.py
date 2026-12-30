from pathlib import Path

import numpy as np
import pytest
import torch

from spamshield.embeddings import (
    WIDTH,
    Encoder,
    identifiers,
    identity,
    pool,
    read_cache,
    settings_for,
    validate,
    write_cache,
)
from spamshield.heldout import assess
from spamshield.minilm import fit_head, load_head
from spamshield.partitions import Example
from spamshield.records import fingerprint, save, sha


def sample(start: int, n: int) -> list[Example]:
    return [
        Example(
            uid=fingerprint(i),
            group=fingerprint(i // 2),
            language="en",
            text="a blue kite",
            label=1 if i % 2 else 0,
        )
        for i in range(start, start + n)
    ]


def test_masked_pooling_and_device_guard() -> None:
    hidden = torch.tensor(
        [[[1.0, 0.0], [1.0, 2.0], [3.0, 5.0]], [[1.0, 2.0], [50.0, 100.0], [200.0, 99.0]]]
    )
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    torch.testing.assert_close(pool(hidden, mask, False), torch.tensor([[1.0, 1.0], [1.0, 2.0]]))
    torch.testing.assert_close(pool(hidden, mask, True).norm(dim=1), torch.ones(2))
    with pytest.raises(ValueError):
        pool(hidden, torch.zeros_like(mask), False)
    with pytest.raises(ValueError):
        pool(hidden, mask[:, :1], False)
    with pytest.raises(RuntimeError, match="CUDA"):
        Encoder(settings_for("sms"), torch.device("cpu"), False)


def test_ordered_cache_and_invalidation(tmp_path: Path) -> None:
    rows = sample(0, 6)
    spec = settings_for("sms")
    run = identity(spec, rows, "fixture", 42)
    matrix = np.random.default_rng(42).normal(size=(6, WIDTH)).astype(np.float32)
    write_cache(tmp_path, run, rows, matrix, 0.0, 2)
    restored, meta = read_cache(tmp_path, run, rows)
    assert meta.key == run.key
    np.testing.assert_array_equal(restored, matrix)
    with pytest.raises(ValueError, match="repeated"):
        identifiers([*rows, rows[0]])
    edited = [rows[0].model_copy(update={"text": "new"}), *rows[1:]]
    for changed in (rows[::-1], edited):
        assert identity(spec, changed, "fixture", 42).key != run.key
        with pytest.raises(ValueError, match="Stale"):
            read_cache(tmp_path, run, changed)
    for variant in (
        spec.model_copy(update={"limit": 32}),
        spec.model_copy(update={"revision": "changed"}),
        spec.model_copy(update={"normalize": False}),
        spec.model_copy(update={"batch_size": 8}),
    ):
        modified = identity(variant, rows, "fixture", 42)
        assert modified.key != run.key
        with pytest.raises(ValueError, match="Stale"):
            read_cache(tmp_path, modified, rows)
    (tmp_path / "features.safetensors").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        read_cache(tmp_path, run, rows)


def test_head_roundtrip_and_validation(tmp_path: Path) -> None:
    rows = sample(0, 40)
    values = np.random.default_rng(42).normal(size=(40, WIDTH)).astype(np.float32)
    key = fingerprint("fixture")
    head = fit_head("sms", "english", rows, values, key, 42)
    path = tmp_path / "head.json"
    save(path, head)
    restored = load_head(path, sha(path), "sms", key)
    np.testing.assert_allclose(restored.score(values[::-1]), head.score(values)[::-1])
    with pytest.raises(ValueError, match="Incompatible"):
        load_head(path, sha(path), "email", key)
    with pytest.raises(ValueError, match="Incompatible"):
        load_head(path, sha(path), "sms", fingerprint("other"))
    with pytest.raises(ValueError, match="languages"):
        fit_head("toxicity", "pooled", rows, values, key, 42)
    for bad in (values[:2], values[:, :5], np.zeros_like(values), np.full_like(values, np.nan)):
        with pytest.raises(ValueError, match="matrix"):
            validate(bad, len(rows))


def test_transfer_keeps_english_calibration_and_thresholds() -> None:
    calibration = sample(0, 48)
    dev = sample(48, 24) + [r.model_copy(update={"language": "es"}) for r in sample(72, 24)]
    rng = np.random.default_rng(42)
    scores = rng.normal(size=48)
    x = rng.normal(size=48)
    result = assess("toxicity", calibration, dev, scores, x, 42, english_only=True)
    by_language = result["languages"]
    assert by_language["es"]["regime"] == "zero_shot"
    assert by_language["en"]["regime"] == "supervised"
    assert by_language["es"]["policy"] == by_language["en"]["policy"]
    assert result["ap"]["macro"] == pytest.approx((result["ap"]["en"] + result["ap"]["es"]) / 2)
    x[24:] += 5.0
    altered = assess("toxicity", calibration, dev, scores, x, 42, english_only=True)
    assert by_language["es"]["policy"] == altered["languages"]["es"]["policy"]
    with pytest.raises(ValueError, match="overlap"):
        assess("toxicity", calibration, calibration, scores, x, 42)
    with pytest.raises(ValueError, match="English-only"):
        assess("toxicity", dev, calibration, scores, x, 42, english_only=True)
