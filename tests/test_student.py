from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from spamshield.backbones import BERT
from spamshield.batches import Inner, order
from spamshield.distil import load_distil
from spamshield.engine import Job, Plan
from spamshield.paired import capture, initial_weights, schedule, validate_design
from spamshield.partitions import Example
from spamshield.records import Run, fingerprint


def fixture(tmp_path: Path) -> Job:
    rows = [
        Example(uid=fingerprint(i), group=fingerprint(i), language="en", label=0, text="blue")
        for i in range(19)
    ]
    run = Run(
        task="sms",
        stage="student",
        mode="fixture",
        seed=42,
        source_code=fingerprint("code"),
        software={},
        configuration={},
        inputs={"backbone": fingerprint("tiny")},
        split=fingerprint("fold"),
        model_revisions={},
    )
    return Job(
        Plan(paired=True),
        run,
        Inner(rows, [], []),
        torch.device("cpu"),
        tmp_path,
        0,
        [[1, i, 2] for i in range(19)],
        [],
    )


def test_paired_initial_weights_and_partial_batches(tmp_path: Path) -> None:
    job = fixture(tmp_path)
    model = torch.nn.Linear(3, 2)
    digest = capture(tmp_path, model, job, 2)
    initial = model.weight.detach().clone()
    with torch.no_grad():
        model.weight.add_(1)
    weights = initial_weights(tmp_path, job, 2, 4, digest)
    restored = load_file(weights)
    assert torch.equal(restored["weight"], initial) and not torch.equal(initial, model.weight)
    path = tmp_path / "design.json"
    contract = validate_design(path, digest, job, 2, 4)
    for epoch, batches in enumerate(contract.epochs):
        assert [len(batch) for batch in batches] == [16, 3]
        assert [uid for batch in batches for uid in batch] == [
            job.rows.train[i].uid for i in order(19, job.run.seed, epoch)
        ]
    for changed in (
        replace(job, train_ids=job.train_ids[::-1]),
        replace(job, plan=Plan(paired=True, rate=1e-4)),
        replace(job, run=job.run.model_copy(update={"seed": 17})),
    ):
        with pytest.raises(ValueError, match="Different"):
            validate_design(path, digest, changed, 2, 4)
    with pytest.raises(ValueError, match="Different"):
        validate_design(path, digest, job, 2, 3)
    with pytest.raises(ValueError, match="Different"):
        validate_design(path, digest, job, 1, 4)
    weights.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        initial_weights(tmp_path, job, 2, 4, digest)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        validate_design(path, digest, job, 2, 4)


def test_pairing_guards_backbone_domains_and_devices(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="pairing"):
        Plan(name=BERT, paired=True)
    with pytest.raises(ValueError, match="pairing"):
        Plan(task="email", paired=True)
    with pytest.raises(ValueError):
        schedule(["repeated", "repeated"], 42, 2, 16)
    path = tmp_path / "checkpoint.safetensors"
    path.write_bytes(b"unsafe")
    with pytest.raises(ValueError, match="checkpoint"):
        load_distil(path, fingerprint("other"), torch.device("cpu"))
    with pytest.raises(ValueError, match="Unsupported"):
        load_distil(path, fingerprint("other"), torch.device("meta"))
