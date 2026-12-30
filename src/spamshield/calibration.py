"""Binary calibration on held-out training scores and explicit decision rules."""

from typing import Any, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score

from .records import Record, Task

Values = NDArray[np.float64]
Method = Literal["raw", "platt", "temperature"]
Kind = Literal["margin", "logit"]


def binary_scores(logits: Values) -> Values:
    if logits.ndim != 2 or logits.shape[1] != 2 or not np.isfinite(logits).all():
        raise ValueError("Expected two finite logits per row")
    return np.asarray(logits[:, 1] - logits[:, 0], dtype=np.float64)


def _check(y: Values, x: Values, *, probabilities: bool = False) -> None:
    if (
        y.ndim != 1
        or y.shape != x.shape
        or not np.isin(y, [0, 1]).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected aligned binary labels and finite scores")
    if probabilities and ((x < 0) | (x > 1)).any():
        raise ValueError("Probability outside the unit interval")


class Calibration(Record):
    method: Method
    kind: Kind
    slope: float = Field(gt=0)
    intercept: float

    @model_validator(mode="after")
    def compatible(self) -> Self:
        if self.kind == "margin" and self.method != "platt":
            raise ValueError("Margins require a fitted probability mapping")
        if self.method == "raw" and (self.slope, self.intercept) != (1.0, 0.0):
            raise ValueError("Invalid uncalibrated link")
        if self.method == "temperature" and self.intercept != 0:
            raise ValueError("Temperature cannot shift logits")
        return self

    def predict(self, x: Values) -> Values:
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError("Expected finite binary scores")
        return np.asarray(expit(x * self.slope + self.intercept), dtype=np.float64)


def fit_calibration(y: Values, x: Values, kind: Kind, method: Method) -> Calibration:
    _check(y, x)
    if len(np.unique(y)) != 2:
        raise ValueError("Both classes are required for calibration")
    if method == "raw":
        return Calibration(kind=kind, method=method, slope=1.0, intercept=0.0)
    if kind == "margin" and method != "platt":
        raise ValueError("Only Platt scaling accepts SVM margins")
    shift = method == "platt"

    def loss(params: Values) -> tuple[float, Values]:
        z = params[0] * x + (params[1] if shift else 0)
        error = expit(z) - y
        value = float(np.mean(np.logaddexp(0.0, z) - y * z))
        grad = [np.mean(error * x)]
        if shift:
            grad.append(np.mean(error))
        return value, np.array(grad, dtype=np.float64)

    fitted = minimize(
        loss,
        [1.0, 0.0] if shift else [1.0],
        method="L-BFGS-B",
        jac=True,
        bounds=[(1e-6, 100.0), (-40.0, 40.0)] if shift else [(0.05, 20.0)],
        options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 500},
    )
    if not fitted.success or not np.isfinite(fitted.fun):
        raise RuntimeError("Probability calibration failed to converge")
    return Calibration(
        kind=kind,
        method=method,
        slope=float(fitted.x[0]),
        intercept=float(fitted.x[1]) if shift else 0.0,
    )


def reliability(y: Values, p: Values, bins: int = 10) -> dict[str, Any]:
    _check(y, p, probabilities=True)
    if bins < 1:
        raise ValueError("Expected a positive bin count")
    indices = np.minimum((p * bins).astype(int), bins - 1)
    rows = []
    error = 0.0
    for i in range(bins):
        selected = indices == i
        n = int(selected.sum())
        confidence = float(p[selected].mean()) if n else None
        observed = float(y[selected].mean()) if n else None
        if observed is not None and confidence is not None:
            error += n * abs(confidence - observed)
        rows.append(
            {
                "lo": i / bins,
                "hi": (i + 1) / bins,
                "n": n,
                "predicted": confidence,
                "observed": observed,
            }
        )
    return {
        "n": len(y),
        "brier": float(np.mean((p - y) ** 2)) if len(y) else None,
        "ece": error / len(y) if len(y) else None,
        "bins": rows,
    }


def calibrate(
    y: Values, x: Values, fold_ids: NDArray[np.int64], kind: Kind, dev_y: Values, dev_x: Values
) -> tuple[Calibration, dict[str, Any]]:
    """Select by Brier on cross-fitted training scores. Dev measures reliability."""
    _check(y, x)
    _check(dev_y, dev_x)
    if fold_ids.shape != y.shape or len(np.unique(fold_ids)) < 2 or (fold_ids < 0).any():
        raise ValueError("Out-of-fold assignments required")
    choices: tuple[Method, ...] = (
        ("platt",) if kind == "margin" else ("raw", "platt", "temperature")
    )
    stats: dict[str, Any] = {}
    fits: dict[str, Calibration] = {}
    for method in choices:
        held = np.empty_like(x, dtype=np.float64)
        variation = []
        for fold in np.unique(fold_ids):
            mask = fold_ids == fold
            model = fit_calibration(y[~mask], x[~mask], kind, method)
            held[mask] = model.predict(x[mask])
            variation.append(float(np.mean((held[mask] - y[mask]) ** 2)))
        fitted = fit_calibration(y, x, kind, method)
        fits[method] = fitted
        stats[method] = {
            "train_crossfit_brier": float(np.mean((held - y) ** 2)),
            "fold_brier_sd": float(np.std(variation)),
            "fit": fitted.model_dump(),
            "dev": reliability(dev_y, fitted.predict(dev_x)),
        }
    selected = min(choices, key=lambda method: stats[method]["train_crossfit_brier"])
    return fits[selected], {
        "selected": selected,
        "methods": stats,
        "kind": kind,
        "raw_ap": float(average_precision_score(dev_y, dev_x))
        if len(np.unique(dev_y)) == 2
        else None,
        "raw_probability_unavailable": "Unbounded SVM margin" if kind == "margin" else None,
    }


class Policy(Record):
    task: Task
    low: float | None = Field(ge=0, le=1)
    high: float | None = Field(ge=0, le=1)
    reason: str | None = None

    @model_validator(mode="after")
    def ordering(self) -> Self:
        if self.high is None and not self.reason:
            raise ValueError("Disabled flags require a reason")
        if self.high is not None and (
            self.task == "toxicity" or self.low is None or self.low > self.high
        ):
            raise ValueError("Incompatible decision thresholds")
        return self

    def decide(self, score: float) -> Literal["flag", "review", "pass"]:
        if not 0 <= score <= 1:
            raise ValueError("Expected a finite probability")
        if self.high is not None and score >= self.high:
            return "flag"
        if self.low is None or score >= self.low:
            return "review"
        return "pass"


def choose(task: Task, y: Values, p: Values) -> Policy:
    _check(y, p, probabilities=True)
    positives = int(y.sum())
    if not positives:
        return Policy(
            task=task,
            low=None,
            high=None,
            reason="Empty dev slice" if not len(y) else "No dev positives",
        )
    order = np.argsort(-p, kind="stable")
    sorted_p = p[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_p) != 0), len(p) - 1]
    tp = np.cumsum(y[order])[ends].astype(np.int64)
    totals = ends + 1
    high = None
    reason = None
    if task == "toxicity":
        reason = "Human review only for toxicity"
        target = 90
    else:
        eligible = np.flatnonzero((totals >= 30) & (tp * 100 >= 98 * totals))
        if eligible.size:
            best = eligible[np.argmax(tp[eligible])]
            high = float(sorted_p[ends[best]])
        else:
            reason = "No dev cutoff reaches 98% precision with 30 or more flags"
        target = 95
    valid = np.flatnonzero(
        (tp * 100 >= target * positives) & (sorted_p[ends] <= (high if high is not None else 1.0))
    )
    if not valid.size:
        return Policy(task=task, low=None, high=None, reason="No feasible combined recall cutoff")
    return Policy(task=task, low=float(sorted_p[ends[valid[0]]]), high=high, reason=reason)


def rates(y: Values, positive: NDArray[np.bool_]) -> dict[str, Any]:
    _check(y, positive.astype(float), probabilities=True)
    tp = int(y[positive].sum())
    n = int(positive.sum())
    count = int(y.sum())
    return {
        "positive": n,
        "tp": tp,
        "fp": n - tp,
        "missed": count - tp,
        "precision": tp / n if n else None,
        "recall": tp / count if count else None,
    }


def evaluate(policy: Policy, y: Values, p: Values) -> dict[str, Any]:
    _check(y, p, probabilities=True)
    decisions = [policy.decide(float(s)) for s in p]
    return {
        "n": len(y),
        "half": rates(y, p >= 0.5),
        "flags": rates(y, np.array([a == "flag" for a in decisions], dtype=bool)),
        "combined": rates(y, np.array([a != "pass" for a in decisions], dtype=bool)),
        "review": decisions.count("review"),
        "review_fraction": decisions.count("review") / len(y) if len(y) else None,
    }
