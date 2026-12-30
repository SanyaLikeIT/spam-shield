import hashlib
from pathlib import Path

import pytest
import torch

from spamshield.backbones import BERT
from spamshield.batches import Inner
from spamshield.checkpoints import Cursor
from spamshield.engine import Job, Plan
from spamshield.finetune import best_epoch
from spamshield.partitions import Example, serialize
from spamshield.records import Run, fingerprint, save, sha
from spamshield.targets import Targets, collect, freeze, read_targets

TEACHER = fingerprint("teacher A")
SPLIT = fingerprint("fold set")


def roster() -> list[Example]:
    return [
        Example(
            uid=fingerprint(i),
            group=fingerprint(["group", i]),
            language="en",
            text="a blue kite",
            label=0 if i % 2 else 1,
        )
        for i in range(4)
    ]


def test_best_uses_first_peak_only_after_training() -> None:
    cursor = Cursor(
        epoch=3,
        offset=0,
        step=12,
        microbatch=2,
        best=TEACHER,
        finished=True,
        curve=[{"ap": 0.5}, {"ap": 0.8}, {"ap": 0.8}],
    )
    assert best_epoch(cursor) == 2
    cases: list[dict[str, object]] = [{"finished": False}, {"best": None}, {"curve": []}]
    for changes in cases:
        with pytest.raises(ValueError):
            best_epoch(cursor.model_copy(update=changes))


def test_cache_pins_raw_values_teacher_and_training_ids(tmp_path: Path) -> None:
    path = tmp_path / "teacher.json"
    values = torch.tensor([[-2.0, 4.0], [1.0, 0.0], [-1.0, 4.0], [7.0, -4.0]])
    rows = roster()
    targets = collect(rows, TEACHER, SPLIT, values)
    assert targets.labels == ("ham", "spam")
    save(path, targets)
    digest = sha(path)
    order = [3, 0, 2, 1]
    result = read_targets(path, digest, TEACHER, SPLIT, [rows[i] for i in order])
    assert torch.equal(result, values[order]) and not result.requires_grad
    with pytest.raises(ValueError, match="Wrong"):
        read_targets(path, digest, fingerprint("B"), SPLIT, rows)
    with pytest.raises(ValueError, match="Wrong"):
        read_targets(path, digest, TEACHER, fingerprint("other"), rows)
    for altered in (
        [rows[0], *rows],
        rows[1:],
        [*rows[:-1], rows[-1].model_copy(update={"text": "changed"})],
    ):
        with pytest.raises(ValueError):
            read_targets(path, digest, TEACHER, SPLIT, altered)
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        read_targets(path, digest, TEACHER, SPLIT, rows)


def test_targets_reject_invalid_logits_or_swapped_labels() -> None:
    rows = roster()
    values = torch.randn(4, 2)
    for bad in (
        values[:, :1],
        values[:3],
        values.long(),
        values.clone().requires_grad_(),
        torch.full_like(values, torch.nan),
    ):
        with pytest.raises(ValueError, match="finite detached"):
            collect(rows, TEACHER, SPLIT, bad)
    data = collect(rows, TEACHER, SPLIT, values).model_dump()
    with pytest.raises(ValueError):
        Targets.model_validate({**data, "labels": ("spam", "ham")})


def test_freeze_rejects_gradients_and_held_out_groups(tmp_path: Path) -> None:
    rows = roster()
    run = Run(
        task="sms",
        stage="teacher",
        mode="fixture",
        seed=42,
        source_code=fingerprint("fixture"),
        software={},
        configuration={},
        inputs={"training": hashlib.sha256(serialize(rows)).hexdigest()},
        split=SPLIT,
        model_revisions={},
    )
    job = Job(
        Plan(name=BERT), run, Inner(rows, [], []), torch.device("cpu"), tmp_path, 0, [[1]] * 4, []
    )
    model = torch.nn.Linear(2, 2)
    path = tmp_path / "teacher.json"
    with pytest.raises(RuntimeError, match="frozen"):
        freeze(path, model, job, TEACHER, 2)
    model.requires_grad_(False).eval()
    model.weight.grad = torch.ones_like(model.weight)
    with pytest.raises(RuntimeError, match="frozen"):
        freeze(path, model, job, TEACHER, 2)
    model.weight.grad = None
    job.rows.calibration.append(rows[1])
    with pytest.raises(ValueError, match="subset"):
        freeze(path, model, job, TEACHER, 2)
    assert not path.exists()
