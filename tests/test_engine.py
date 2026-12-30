"""Offline unit tests. The tiny random encoders only exercise execution paths."""

import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertTokenizerFast,
    DistilBertConfig,
    DistilBertForSequenceClassification,
)

from spamshield.backbones import DISTIL, XLM, snapshot, specification
from spamshield.batches import encode, inner_split, order, pad, truncation
from spamshield.checkpoints import (
    Cursor,
    checkpoint,
    randomness,
    reset_randomness,
    restore_step,
    seed_all,
)
from spamshield.engine import Plan, objective, reduced_batch, require_cuda
from spamshield.partitions import Example
from spamshield.records import Run, fingerprint

CPU = torch.device("cpu")


def examples() -> list[Example]:
    return [
        Example(
            uid=fingerprint(i),
            group=fingerprint(i // 2),
            language="en",
            label=1 if i % 2 else 0,
            text="a blue kite" if i % 2 else "blue",
        )
        for i in range(120)
    ]


def test_inner_groups_and_sampler() -> None:
    rows = examples()
    result = inner_split(rows, 42, pilot=False)
    sets = [
        {r.group for r in part} for part in (result.train, result.validation, result.calibration)
    ]
    assert sum(map(len, sets)) == len(set.union(*sets)) == 60
    assert len(result.train) + len(result.validation) + len(result.calibration) == 120
    small = inner_split(rows, 42, pilot=True)
    assert len(small.train) == 64
    assert small == inner_split(rows, 42, pilot=True)
    assert set(small.train) <= set(result.train)
    permutation = order(19, 42, 1)
    assert sorted(permutation) == list(range(19))
    assert permutation != order(19, 42, 0)
    assert permutation[16:] == order(19, 42, 1)[16:]


def test_tiny_real_training_and_distillation(tmp_path: Path) -> None:
    seed_all(42)
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nblue\nkite\n")
    tok = BertTokenizerFast(vocab_file=str(vocab))  # type: ignore[no-untyped-call]
    rows = examples()[:2]
    ids = encode(tok, rows, 4)
    assert ids == [[2, 6, 3], [2, 5, 6, 3]]
    counts = truncation(tok, rows, [3, 4, 5])
    assert counts["truncated"] == {"3": 1, "4": 1, "5": 0}
    assert counts["lost_tokens"] == {"3": 2, "4": 1, "5": 0}
    inputs = pad(ids, 0, CPU)
    assert inputs["attention_mask"].tolist() == [[1, 1, 1, 0], [1, 1, 1, 1]]
    assert pad(ids[:1], 0, CPU)["input_ids"].shape == (1, 3)
    teacher = BertForSequenceClassification(  # type: ignore[no-untyped-call]
        BertConfig(  # type: ignore[no-untyped-call]
            vocab_size=8,
            num_hidden_layers=1,
            hidden_size=16,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=16,
        )
    )
    student = DistilBertForSequenceClassification(
        DistilBertConfig(  # type: ignore[no-untyped-call]
            vocab_size=8, n_layers=1, dim=16, n_heads=2, hidden_dim=32, max_position_embeddings=16
        )
    )
    labels = torch.tensor([0, 1])

    def step(model: Any, soft: torch.Tensor | None) -> None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        initial = model.classifier.weight.detach().clone()
        logits = model(**inputs).logits
        assert logits.shape == (2, 2)
        loss = objective(logits, labels, soft)
        torch.autograd.backward(loss)
        assert torch.isfinite(loss) and torch.isfinite(model.classifier.weight.grad).all()
        optimizer.step()
        assert not torch.equal(initial, model.classifier.weight)
        optimizer.zero_grad(set_to_none=True)

    step(teacher, None)
    teacher.eval()  # type: ignore[no-untyped-call]
    with torch.no_grad():
        targets = teacher(**inputs).logits
    step(student, targets)
    assert all(p.grad is None for p in teacher.parameters())
    with pytest.raises(ValueError, match="align"):
        objective(targets, labels, targets[:1])


def test_checkpoint_uses_complete_identity_and_rejects_damage(tmp_path: Path) -> None:
    run = Run(
        task="sms",
        stage="engine",
        mode="fixture",
        seed=42,
        source_code=fingerprint("v1"),
        software={"torch": "fixture"},
        configuration={"batch": 2},
        inputs={"rows": fingerprint([1, 2])},
        split=fingerprint("train"),
        model_revisions={"tiny": "random"},
    )
    cursor = Cursor(epoch=0, offset=2, step=1, microbatch=2)
    seed_all(42)
    checkpoint(tmp_path, run, cursor, {"rng": randomness(CPU), "value": torch.ones(2)})
    expected = (random.random(), np.random.random(), torch.rand(1).item())
    loaded, state = restore_step(tmp_path, run)
    assert loaded == cursor and torch.equal(state["value"], torch.ones(2))
    reset_randomness(state["rng"], CPU)
    assert (random.random(), np.random.random(), torch.rand(1).item()) == expected
    for changes in (
        {"source_code": fingerprint("v2")},
        {"inputs": {"rows": fingerprint([2, 1])}},
        {"split": fingerprint("different")},
        {"model_revisions": {"tiny": "other"}},
        {"configuration": {"batch": 3}},
        {"seed": 7},
    ):
        with pytest.raises(ValueError, match="Changed"):
            restore_step(tmp_path, run.model_copy(update=changes))
    checkpoint(tmp_path, run, cursor, {"rng": randomness(CPU)})
    paths = list(tmp_path.glob("*.pt"))
    assert len(paths) == 1
    paths[0].write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        restore_step(tmp_path, run)


def test_device_limits_and_oom_policy() -> None:
    with pytest.raises(RuntimeError, match="CUDA"):
        require_cuda(CPU)
    plan = Plan()
    assert plan.microbatch == 2 and plan.effective == 16
    assert plan.effective // reduced_batch(plan, 2) == 16
    with pytest.raises(RuntimeError, match="exhausted"):
        reduced_batch(plan, 1)
    with pytest.raises(ValueError):
        Plan(epochs=4)
    with pytest.raises(ValueError):
        Plan(name=XLM, task="sms")
    invalid_batches: list[list[list[int]]] = [[], [[]]]
    for invalid in invalid_batches:
        with pytest.raises(ValueError):
            pad(invalid, 0, CPU)


def test_pinned_files_checked_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPAMSHIELD_STORE", str(tmp_path))
    spec = specification(DISTIL)
    folder = tmp_path / "pretrained" / spec.revision
    folder.mkdir(parents=True)
    (folder / "config.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="invalid pinned"):
        snapshot(DISTIL)
    with pytest.raises(ValueError, match="Unregistered"):
        snapshot("not-in-registry")
