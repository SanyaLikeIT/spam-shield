"""Simulate a template annotation budget without exposing labels to the sampler."""

import random
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import entr
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import average_precision_score

from .calibration import Values
from .linear import Options, check_classes, estimator, sparse
from .partitions import Example
from .records import fingerprint

Strategy = Literal["random", "entropy"]
METHODS: tuple[Strategy, ...] = ("random", "entropy")
SEEDS = (17, 42, 73)
BUDGETS = (32, 64, 128, 256, 512)
WIDTH = 2**17
LIMIT = 4096


def representatives(rows: list[Example]) -> list[Example]:
    by_group: dict[str, Example] = {}
    for row in sorted(rows, key=lambda r: r.uid):
        by_group.setdefault(row.group, row)
    return [by_group[key] for key in sorted(by_group)]


def features(rows: list[Example]) -> csr_matrix:
    # Stateless hashing keeps the representation independent of query history.
    vectorizer = HashingVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        n_features=WIDTH,
        alternate_sign=False,
        dtype=np.float32,
        norm="l2",
    )
    return sparse(vectorizer.transform([row.text[:LIMIT] for row in rows]))


class Oracle:
    def __init__(self, rows: list[Example]):
        if not rows or len({r.group for r in rows}) != len(rows):
            raise ValueError("Expected distinct annotation groups")
        self._labels = {i: r.label for i, r in enumerate(rows)}
        self.history: list[int] = []

    def query(self, index: int) -> int:
        if index not in self._labels:
            raise ValueError("Unknown or previously acquired template")
        self.history.append(index)
        return self._labels.pop(index)


def uncertain(prob: Values, indices: list[int], amount: int) -> list[int]:
    if (
        prob.shape != (len(indices),)
        or not np.isfinite(prob).all()
        or np.any((prob < 0) | (prob > 1))
        or amount < 0
        or len(indices) != len(set(indices))
    ):
        raise ValueError("Invalid entropy input")
    entropy = entr(prob) + entr(1 - prob)
    rank = np.argsort(-entropy, kind="stable")
    return [indices[int(i)] for i in rank[:amount]]


def metrics(rows: list[Example], prob: Values) -> dict[str, dict[str, float]]:
    if prob.shape != (len(rows),) or not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError("Invalid validation probabilities")
    y = np.asarray([r.label for r in rows])

    def measure(indices: list[int]) -> dict[str, float]:
        target = y[indices]
        if set(target) != {0, 1}:
            raise ValueError("Two validation classes required")
        p = prob[indices]
        return {
            "ap": float(average_precision_score(target, p)),
            "recall": float(np.mean(p[target == 1] >= 0.5)),
        }

    results: dict[str, dict[str, float]] = {
        lang: measure([i for i, r in enumerate(rows) if r.language == lang])
        for lang in sorted({r.language for r in rows})
    }
    results["macro"] = {
        name: float(np.mean([entry[name] for entry in results.values()]))
        for name in ("ap", "recall")
    }
    results["pooled"] = measure(list(range(len(rows))))
    return results


def simulate(
    matrix: csr_matrix,
    validation: csr_matrix,
    valid_rows: list[Example],
    query: Callable[[int], int],
    strategy: Strategy,
    seed: int,
    budgets: Sequence[int] = BUDGETS,
) -> list[dict[str, Any]]:
    if (
        not budgets
        or budgets[0] < 2
        or list(budgets) != sorted(set(budgets))
        or strategy not in METHODS
        or matrix.shape[1] != validation.shape[1]
        or validation.shape[0] != len(valid_rows)
    ):
        raise ValueError("Invalid simulation design")
    rng = random.Random(seed)
    pool = list(range(matrix.shape[0]))
    rng.shuffle(pool)
    acquired: list[int] = []
    labels = []
    rounds = []
    model = None
    for target in budgets:
        needed = min(target - len(acquired), len(pool))
        if needed <= 0:
            break
        if model is not None and strategy == "entropy":
            probabilities = np.asarray(model.predict_proba(matrix[pool])[:, 1], dtype=np.float64)
            chosen = uncertain(probabilities, pool, needed)
        else:
            chosen = pool[:needed]
        taken = set(chosen)
        pool = [i for i in pool if i not in taken]
        for i in chosen:
            labels.append(query(i))
            acquired.append(i)
        if set(labels) != {0, 1}:
            raise ValueError("Initial paid sample must include both classes")
        if len(set(acquired)) != len(acquired) or len(acquired) != min(target, matrix.shape[0]):
            raise RuntimeError("Query budget violation")
        # A fresh fit only sees the queried representatives.
        model = estimator("logistic", Options(balanced=True), seed)
        model.fit(matrix[acquired], labels)
        check_classes(model)
        scores = np.asarray(model.predict_proba(validation)[:, 1], dtype=np.float64)
        rounds.append(
            {
                "requested": target,
                "actual": len(acquired),
                "new": chosen,
                "positive": sum(labels),
                "iterations": int(model.n_iter_[0]),
                "weight_bytes": model.coef_.nbytes + model.intercept_.nbytes,
                "exhausted": not pool,
                "metrics": metrics(valid_rows, scores),
            }
        )
        if not pool:
            break
    if not rounds:
        raise ValueError("No available groups")
    return rounds


def experiment(train: list[Example], validation: list[Example]) -> dict[str, Any]:
    if {r.group for r in train} & {r.group for r in validation}:
        raise ValueError("Validation group in annotation pool")
    rows = representatives(train)
    matrix = features(rows)
    valid = features(validation)
    trials = []
    for seed in SEEDS:
        start = None
        for strategy in METHODS:
            source = Oracle(rows)
            rounds = simulate(matrix, valid, validation, source.query, strategy, seed)
            if source.history != [i for step in rounds for i in step["new"]]:
                raise RuntimeError("Unrecorded label query")
            if start is not None and start != rounds[0]:
                raise RuntimeError("Different paired starting points")
            start = rounds[0]
            trials.append({"strategy": strategy, "seed": seed, "rounds": rounds})
    return {
        "pool_order": fingerprint([r.uid for r in rows]),
        "groups": len(rows),
        "validation_order": fingerprint([r.uid for r in validation]),
        "validation_rows": len(validation),
        "trials": trials,
    }
