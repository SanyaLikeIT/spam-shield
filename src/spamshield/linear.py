"""Sparse text features, binary estimators and declarative model bundles."""

import math
import re
import time
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal, Self, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator
from scipy.sparse import csr_array, csr_matrix
from sklearn.base import TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .partitions import Example
from .records import Digest, Record, Task, sha

View = Literal["word", "char", "union"]
Block = Literal["word", "char"]
Method = Literal["dummy", "nb", "logistic", "svc"]
METHODS: tuple[Method, ...] = ("dummy", "nb", "logistic", "svc")
VIEWS: tuple[View, ...] = ("word", "char", "union")
Scores = NDArray[np.float64]


class Options(Record):
    min_df: int = Field(default=2, gt=0)
    max_features: int = Field(default=24000, gt=0, le=100000)
    max_chars: int = Field(default=4096, gt=0)
    c: float = Field(default=1.0, gt=0)
    alpha: float = Field(default=1.0, gt=0)
    balanced: bool = False
    masked: bool = False


def _prepare(text: str, limit: int, masked: bool) -> str:
    value = text[:limit].lower()
    if masked:
        value = re.sub(r"(?:https?://|www\.)\S+", " urltoken ", value)
        value = re.sub(r"(?<!\S)\S+@\S+", " emailtoken ", value)
        value = re.sub(r"\d+", " numbertoken ", value)
    return value


def vectorizer(
    block: Block, options: Options, vocab: dict[str, int] | None = None
) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="word" if block == "word" else "char_wb",
        ngram_range=(1, 2) if block == "word" else (3, 5),
        preprocessor=partial(_prepare, limit=options.max_chars, masked=options.masked),
        lowercase=False,
        sublinear_tf=True,
        min_df=options.min_df,
        max_features=options.max_features,
        dtype=np.float32,
        vocabulary=vocab,
    )


def blocks(view: View) -> tuple[Block, ...]:
    return ("word", "char") if view == "union" else (view,)


def _union(items: list[tuple[str, TfidfVectorizer]]) -> FeatureUnion:
    # sklearn-stubs omits TransformerMixin from the vectorizer's bases.
    return FeatureUnion([(name, cast(TransformerMixin, v)) for name, v in items], n_jobs=1)


def features(view: View, options: Options) -> FeatureUnion:
    return _union([(block, vectorizer(block, options)) for block in blocks(view)])


def sparse(value: object) -> csr_matrix:
    if not isinstance(value, (csr_matrix, csr_array)) or value.dtype != np.float32:
        raise ValueError("Expected sparse float32 features")
    return csr_matrix(value, copy=False)


def estimator(method: Method, options: Options, seed: int) -> Any:
    weight: Literal["balanced"] | None = "balanced" if options.balanced else None
    if method == "dummy":
        return DummyClassifier(strategy="prior")
    if method == "nb":
        return MultinomialNB(alpha=options.alpha)
    if method == "logistic":
        return LogisticRegression(
            C=options.c, solver="liblinear", random_state=seed, max_iter=500, class_weight=weight
        )
    if method == "svc":
        return LinearSVC(
            C=options.c, random_state=seed, dual=True, max_iter=5000, class_weight=weight
        )
    raise ValueError("Unknown estimator")


def check_classes(model: Any) -> None:
    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError("Expected class order 0, 1")


def margin(model: Any, matrix: csr_matrix) -> Scores:
    check_classes(model)
    if hasattr(model, "decision_function"):
        values = model.decision_function(matrix)
    elif isinstance(model, MultinomialNB):
        logp = model.predict_log_proba(matrix)
        values = logp[:, 1] - logp[:, 0]
    else:
        prob = model.predict_proba(matrix)[:, 1]
        values = np.log(prob / (1 - prob))
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (matrix.shape[0],) or not np.isfinite(result).all():
        raise ValueError("Non-finite or invalid classifier scores")
    return result


@dataclass
class Fit:
    method: Method
    view: View
    pipeline: Pipeline
    scores: Scores
    fit_seconds: float
    iterations: int | None
    width: int

    @property
    def name(self) -> str:
        return f"{self.view}_{self.method}"


def fit_views(
    train: list[Example],
    valid: list[Example],
    options: Options,
    seed: int,
    views: tuple[View, ...] = VIEWS,
    methods: tuple[Method, ...] = METHODS,
) -> Iterator[Fit]:
    """Reuse fitted feature blocks only among estimators in this fold."""
    if not train or not valid or {r.label for r in train} != {0, 1}:
        raise ValueError("Both training classes and validation inputs are required")
    labels = np.array([r.label for r in train], dtype=np.int64)
    widest: View = views[0] if len(views) == 1 else "union"
    transform = features(widest, options)
    preprocessing = Pipeline([("tfidf", transform)])
    training = sparse(preprocessing.fit_transform([r.text for r in train]))
    validation = sparse(preprocessing.transform([r.text for r in valid]))
    vectors: dict[str, TfidfVectorizer] = dict(transform.get_params(deep=False)["transformer_list"])
    for view in views:
        if view == widest:
            fitted = transform
            x, held = training, validation
        else:
            width = len(vectors["word"].vocabulary_)
            columns = slice(0, width) if view == "word" else slice(width, None)
            x, held = training[:, columns], validation[:, columns]
            fitted = _union([(view, vectors[view])])
        for method in methods:
            classifier = estimator(method, options, seed)
            start = time.monotonic()
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                try:
                    classifier.fit(x, labels)
                except ConvergenceWarning:
                    raise RuntimeError(f"Convergence failure for {view}/{method}") from None
            seconds = time.monotonic() - start
            count = getattr(classifier, "n_iter_", None)
            yield Fit(
                method,
                view,
                Pipeline([("tfidf", fitted), ("model", classifier)]),
                margin(classifier, held),
                seconds,
                int(np.max(count)) if count is not None else None,
                int(x.shape[1]),
            )


class Dictionary(Record):
    block: Block
    terms: list[str]
    idf: list[float]

    @model_validator(mode="after")
    def check(self) -> Self:
        if (
            not self.terms
            or len(set(self.terms)) != len(self.terms)
            or len(self.idf) != len(self.terms)
            or min(self.idf) < 1
        ):
            raise ValueError("Invalid feature dictionary")
        return self


class Bundle(Record):
    task: Task
    split: Digest
    seed: int
    options: Options
    view: View
    method: Method
    dictionaries: list[Dictionary]
    weights: list[float]
    bias: float

    @model_validator(mode="after")
    def check(self) -> Self:
        if (
            tuple(d.block for d in self.dictionaries) != blocks(self.view)
            or sum(len(d.terms) for d in self.dictionaries) != len(self.weights)
            or any(len(d.terms) > self.options.max_features for d in self.dictionaries)
        ):
            raise ValueError("Incompatible classifier dimensions")
        return self

    def transformer(self) -> FeatureUnion:
        items: list[tuple[str, TfidfVectorizer]] = []
        for d in self.dictionaries:
            v = vectorizer(d.block, self.options, {word: i for i, word in enumerate(d.terms)})
            v.idf_ = np.asarray(d.idf, dtype=np.float32)
            items.append((d.block, v))
        return _union(items)

    def score(self, texts: list[str]) -> Scores:
        matrix = sparse(self.transformer().transform(texts))
        scores = np.asarray(
            matrix @ np.asarray(self.weights, dtype=np.float64) + self.bias, dtype=np.float64
        )
        if not np.isfinite(scores).all():
            raise ValueError("Invalid bundle scores")
        return scores


def export(fit: Fit, task: Task, split: str, seed: int, options: Options) -> Bundle:
    classifier = fit.pipeline.named_steps.model
    check_classes(classifier)
    dictionaries = [
        Dictionary(block=name, terms=v.get_feature_names_out().tolist(), idf=v.idf_.tolist())
        for name, v in fit.pipeline.named_steps.tfidf.transformer_list
    ]
    if fit.method == "dummy":
        weights = np.zeros(fit.width)
        bias = math.log(classifier.class_prior_[1] / classifier.class_prior_[0])
    elif fit.method == "nb":
        weights = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
        bias = classifier.class_log_prior_[1] - classifier.class_log_prior_[0]
    else:
        weights = classifier.coef_[0]
        bias = classifier.intercept_[0]
    return Bundle(
        task=task,
        split=split,
        seed=seed,
        options=options,
        view=fit.view,
        method=fit.method,
        dictionaries=dictionaries,
        weights=weights.tolist(),
        bias=float(bias),
    )


def load_bundle(path: Path, digest: str, task: Task, split: str) -> Bundle:
    if path.is_symlink() or path.stat().st_size > 64 * 1024 * 1024 or sha(path) != digest:
        raise ValueError("Bundle digest mismatch")
    bundle = Bundle.model_validate_json(path.read_bytes())
    if bundle.task != task or bundle.split != split:
        raise ValueError("Bundle provenance mismatch")
    return bundle
