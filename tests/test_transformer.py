from pathlib import Path

import numpy as np
import pytest
import torch

from spamshield.backbones import ROBERTA, specification
from spamshield.contrast import dev_scores
from spamshield.partitions import Example, split_key
from spamshield.records import Run, atomic, canonical, fingerprint
from spamshield.transformer import compatible, load_classifier


def roberta_run() -> Run:
    spec = specification(ROBERTA)
    return Run(
        task="sms",
        stage="roberta",
        mode="fixture",
        seed=42,
        source_code=fingerprint("code"),
        software={},
        configuration={"labels": ["ham", "spam"]},
        split=split_key("sms"),
        inputs={"backbone": fingerprint(spec.model_dump())},
        model_revisions={ROBERTA: spec.revision},
    )


def test_reject_incompatible_classifier_and_tokenizer(tmp_path: Path) -> None:
    run = roberta_run()
    assert compatible(run, "sms", "roberta") == ROBERTA
    for changes in (
        {"configuration": {"labels": ["spam", "ham"]}},
        {"split": fingerprint("other")},
        {"model_revisions": {ROBERTA: "other"}},
        {"inputs": {"backbone": fingerprint("wrong")}},
    ):
        with pytest.raises(ValueError):
            compatible(run.model_copy(update=changes), "sms", "roberta")
    with pytest.raises(ValueError):
        compatible(run, "email", "roberta")
    with pytest.raises(ValueError):
        compatible(run, "sms", "teacher")
    weights = tmp_path / "weights.safetensors"
    weights.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checkpoint"):
        load_classifier(ROBERTA, weights, fingerprint("valid"), torch.device("cpu"))


def test_comparison_requires_identical_dev_order_and_recomputes_ap(tmp_path: Path) -> None:
    rows = [
        Example(
            uid=fingerprint(i),
            group=fingerprint(i),
            text="blue",
            language="en",
            label=0 if i == 0 else 1,
        )
        for i in range(2)
    ]
    order = fingerprint([r.uid for r in rows])
    summary = {
        "dev_order": order,
        "ap": {"pooled": 1.0},
        "calibration": {"selected": "raw"},
        "languages": {
            "en": {
                "dev": {"flags": {}, "combined": {}, "review": 0},
                "reliability": {"brier": 0.1, "ece": 0.2},
            }
        },
    }
    atomic(tmp_path / "comparison.json", canonical(summary))
    path = tmp_path / "dev.json"
    atomic(path, canonical({"order": order, "margins": [-1.0, 1.0]}))
    scores, stats = dev_scores(tmp_path, rows)
    np.testing.assert_array_equal(scores, [-1.0, 1.0])
    assert stats["ap"] == 1.0
    with pytest.raises(ValueError, match="order"):
        dev_scores(tmp_path, rows[::-1])
    atomic(path, canonical({"order": order, "margins": [1.0, -1.0]}))
    with pytest.raises(ValueError, match="precision"):
        dev_scores(tmp_path, rows)
    atomic(path, canonical({"order": order, "margins": [1.0]}))
    with pytest.raises(ValueError, match="Malformed"):
        dev_scores(tmp_path, rows)
