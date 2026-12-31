import random
from pathlib import Path
from statistics import stdev
from typing import Literal

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from spamshield.active import (
    BUDGETS,
    SEEDS,
    Oracle,
    experiment,
    metrics,
    representatives,
    simulate,
    uncertain,
)
from spamshield.learning_curves import aggregate, chart
from spamshield.partitions import Example
from spamshield.records import canonical, fingerprint


def example(i: int, language: Literal["en", "es", "de"] = "en") -> Example:
    return Example(
        uid=fingerprint(["uid", i]),
        group=fingerprint(["group", i]),
        text=f"synthetic note {i % 7} " + ("reminder" if i % 2 else "calendar"),
        label=1 if i % 2 else 0,
        language=language,
    )


def test_unique_representatives_and_unknown_labels() -> None:
    a, b = example(0), example(1)
    other = b.model_copy(update={"group": a.group})
    assert representatives([a, other]) == [min([a, other], key=lambda row: row.uid)]
    with pytest.raises(ValueError, match="distinct"):
        Oracle([a, other])
    with pytest.raises(ValueError, match="Validation group"):
        experiment([a, b], [other])
    oracle = Oracle([b])
    assert oracle.query(0) == 1
    for invalid in [0, -1, 1]:
        with pytest.raises(ValueError, match="previously"):
            oracle.query(invalid)
    assert oracle.history == [0]


def test_entropy_ranking_and_stable_ties() -> None:
    prob = np.array([0.0, 0.1, 0.5, 1.0, 0.5])
    assert uncertain(prob, [8, 6, 4, 3, 5], 3) == [4, 5, 6]
    for value in [-0.1, 1.1, np.nan, np.inf]:
        with pytest.raises(ValueError, match="entropy"):
            uncertain(np.array([value]), [1], 1)
    with pytest.raises(ValueError, match="entropy"):
        uncertain(np.array([0.5, 0.5]), [3, 3], 1)


def test_sampling_is_blind_to_unqueried_and_validation_labels() -> None:
    # Decide each answer only when the sampler asks for it.
    matrix = csr_matrix(np.arange(30, dtype=np.float32).reshape(10, 3))
    valid = [example(20), example(21)]
    history: list[int] = []

    def answer(index: int) -> int:
        assert index not in history
        history.append(index)
        return len(history) % 2

    def trace(rows: list[Example]) -> list[list[int]]:
        history.clear()
        steps = simulate(matrix, matrix[:2], rows, answer, "entropy", 17, [2, 5, 12, 14])
        assert [s["actual"] for s in steps] == [2, 5, 10]
        assert [s["exhausted"] for s in steps] == [False, False, True]
        assert [s["positive"] for s in steps] == [1, 3, 5]
        assert history == [i for s in steps for i in s["new"]]
        return [s["new"] for s in steps]

    assert trace(valid) == trace(valid[::-1])
    with pytest.raises(ValueError, match="both classes"):
        simulate(matrix, matrix[:2], valid, lambda _: 0, "random", 17, [2, 4])
    for budgets in [[], [1], [2, 2], [4, 3]]:
        with pytest.raises(ValueError, match="design"):
            simulate(matrix, matrix[:2], valid, answer, "random", 17, budgets)
    with pytest.raises(ValueError, match="No available"):
        simulate(matrix[:0], matrix[:2], valid, answer, "entropy", 17)


def test_language_mean_is_unweighted() -> None:
    rows = [example(i, "en" if i < 4 else "es") for i in range(6)]
    scores = metrics(rows, np.array([0.0, 0.5, 0.1, 0.9, 0.9, 0.0]))
    assert scores["macro"]["recall"] == 0.5
    assert scores["pooled"]["recall"] == pytest.approx(2 / 3)
    assert scores["macro"]["ap"] == 0.75
    with pytest.raises(ValueError, match="Two validation"):
        metrics(rows[:5], np.zeros(5))
    with pytest.raises(ValueError, match="probabilities"):
        metrics(rows, np.full(6, np.nan))


def test_paid_start_full_budgets_replay_and_plot(tmp_path: Path) -> None:
    rows = [example(i) for i in range(550)]
    valid = [example(i) for i in range(550, 580)]
    result = experiment(rows, valid)
    trials = result["trials"]
    assert b"synthetic note" not in canonical(result)
    assert experiment(rows[::-1], valid) == result
    for seed in SEEDS:
        random_run, entropy = [t["rounds"] for t in trials if t["seed"] == seed]
        assert random_run[0] == entropy[0]
        order = list(range(len(rows)))
        random.Random(seed).shuffle(order)
        assert [i for step in random_run for i in step["new"]] == order[:512]
        assert 0 < random_run[0]["positive"] < 32
        for trial in [random_run, entropy]:
            ids: list[int] = []
            for budget, step in zip(BUDGETS, trial, strict=True):
                ids.extend(step["new"])
                assert len(set(ids)) == len(ids) == step["actual"] == budget
                assert step["iterations"] > 0
    summary = aggregate(trials[::-1])
    assert summary == aggregate(trials)
    for point in summary:
        ap = point["metrics"]["macro"]["ap"]
        assert ap["sd"] == pytest.approx(stdev(ap["values"]))
    chart(tmp_path / "curves.png", "sms", summary)
    assert (tmp_path / "curves.png").read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="Incomplete"):
        aggregate(trials[1:])
    trials[0]["rounds"][0]["actual"] += 1
    with pytest.raises(ValueError, match="Unmatched"):
        aggregate(trials)
