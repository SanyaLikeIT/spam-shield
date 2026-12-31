from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from spamshield.contrast import paired_ap
from spamshield.engine import objective
from spamshield.partitions import Example
from spamshield.records import fingerprint, save, sha
from spamshield.targets import collect, read_targets


def examples() -> list[Example]:
    return [
        Example(
            uid=fingerprint(i),
            group=fingerprint(i // 2),
            language="en",
            text="a blue kite",
            label=1 if i % 2 else 0,
        )
        for i in range(10)
    ]


def test_teacher_to_student_kl_direction_and_detached_gradients() -> None:
    teacher = torch.tensor([[0.5, -1.0], [3.0, -4.0]], requires_grad=True)
    student = torch.tensor([[4.0, -5.0], [0.2, 0.1]], requires_grad=True)
    labels = torch.tensor([1, 0])
    actual = objective(student, labels, teacher)
    p = torch.softmax(teacher.detach() / 2, dim=-1)
    q = torch.softmax(student.detach() / 2, dim=-1)
    kl = (p * (p.log() - q.log())).sum(dim=1).mean()
    reverse = (q * (q.log() - p.log())).sum(dim=1).mean()
    hard = F.cross_entropy(student, labels)
    torch.testing.assert_close(actual, 0.5 * hard + 2 * kl)
    assert not torch.isclose(actual, 0.5 * hard + 2 * reverse)
    torch.autograd.backward(actual)
    assert teacher.grad is None and student.grad is not None
    assert torch.isfinite(student.grad).all() and student.grad.abs().sum() > 0


def test_zero_alpha_identity_and_zero_kl() -> None:
    values = torch.tensor([[1.0, -2.0], [3.0, -0.1]])
    y = torch.tensor([1, 0])
    assert torch.equal(objective(values, y, -values, alpha=0), F.cross_entropy(values, y))
    assert abs(float(objective(values, y, values, alpha=1))) < 1e-6
    for alpha, temp in ((1.01, 2.0), (-1.0, 2.0), (0.5, 0.0), (0.5, float("nan"))):
        with pytest.raises(ValueError):
            objective(values, y, values, alpha=alpha, temperature=temp)


def test_wrong_ids_duplicate_and_corruption(tmp_path: Path) -> None:
    rows = examples()
    teacher = fingerprint("teacher")
    split = fingerprint("split")
    file = tmp_path / "logits.json"
    values = torch.arange(20, dtype=torch.float32).reshape(10, 2)
    save(file, collect(rows, teacher, split, values))
    digest = sha(file)
    assert torch.equal(read_targets(file, digest, teacher, split, rows[::-1]), values.flip(0))
    with pytest.raises(ValueError, match="roster"):
        read_targets(
            file,
            digest,
            teacher,
            split,
            [*rows[:-1], rows[-1].model_copy(update={"uid": fingerprint("unknown")})],
        )
    with pytest.raises(ValueError, match="distinct"):
        read_targets(file, digest, teacher, split, [*rows[:-1], rows[0]])
    file.write_bytes(b"{}")
    with pytest.raises(ValueError, match="checksum"):
        read_targets(file, digest, teacher, split, rows)


def test_paired_bootstrap_resamples_whole_groups() -> None:
    rows = examples()
    y = np.asarray([r.label for r in rows], dtype=np.float64)
    scores = {"a": y, "b": -y, "same": y}
    result = paired_ap(rows, scores, "a", 42, 20)
    assert result == paired_ap(rows, scores, "a", 42, 20)
    assert result["groups"] == 5 and result["undefined"] == 0
    assert result["contrasts"]["b"] == {"delta": 0.5, "interval": [0.5, 0.5]}
    assert result["contrasts"]["same"] == {"delta": 0.0, "interval": [0.0, 0.0]}
    with pytest.raises(ValueError):
        paired_ap(rows, {"a": y, "b": y[1:]}, "a", 42, 20)
