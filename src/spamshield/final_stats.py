"""Whole-template uncertainty, with shared draws for language means and paired differences."""

from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from .calibration import Policy, Values, reliability
from .partitions import Example
from .records import Task, fingerprint
from .robustness import REPEATS, _statistics, decisions, interval

Stats = dict[str, Values]
Samples = dict[str, Stats]
Table = dict[str, Any]


def ratios(
    y: Values, p: Values, actions: np.ndarray[Any, Any], flags: bool
) -> Callable[[Values], Stats]:
    scorer = _statistics(y, p, actions)
    bins = np.minimum((p * 10).astype(int), 9)
    calibration = np.eye(10)[bins] * (p - y)[:, None]
    rules = {"half": p >= 0.5, "combined": actions != "pass"}
    if flags:
        rules["flag"] = actions == "flag"

    def compute(w: Values) -> Stats:
        ap, _, brier = scorer(w).T
        n = w.sum(axis=1)
        pos = w @ y
        neg = n - pos
        review = w @ (actions == "review")
        with np.errstate(divide="ignore", invalid="ignore"):
            result: Stats = {
                "n": n,
                "positive": pos,
                "prevalence": pos / n,
                "ap": ap,
                "brier": brier,
                "ece": np.abs(w @ calibration).sum(axis=1) / n,
                "review": review,
                "review_fraction": review / n,
                "coverage": 1 - review / n,
            }
            for name, mask in rules.items():
                tp = w @ (mask * y)
                fp = w @ (mask * (1 - y))
                tn = neg - fp
                fn = pos - tp
                f1 = 2 * tp / (2 * tp + fp + fn)
                values = {
                    "tp": tp,
                    "fp": fp,
                    "tn": tn,
                    "fn": fn,
                    "precision": tp / (tp + fp),
                    "recall": tp / pos,
                    "fpr": fp / neg,
                    "f1": f1,
                    "macro_f1": f1 / 2 + tn / (2 * tn + fn + fp),
                }
                result.update({name + "_" + k: v for k, v in values.items()})
        return result

    return compute


def summarize(series: Stats) -> Table:
    return {k: float(v[0]) if np.isfinite(v[0]) else None for k, v in series.items()}


def bands(series: Stats) -> Table:
    return {k: interval(v[1:]) for k, v in series.items()}


def difference(a: Samples, b: Samples) -> Table:
    results = {}
    for lang, left in a.items():
        right = b[lang]
        delta = {
            k: left[k] - right[k]
            for k in (
                "ap",
                "half_macro_f1",
                "brier",
                "combined_recall",
                "review_fraction",
                "flag_precision",
                "flag_recall",
            )
            if k in left and k in right
        }
        results[lang] = {"estimate": summarize(delta), "intervals": bands(delta)}
    return results


def details(
    task: Task,
    rows: list[Example],
    prob: Values,
    policy: dict[str, Policy],
    series: Stats,
    priors: list[float],
) -> Table:
    y = np.asarray([r.label for r in rows], dtype=float)
    actions = decisions(rows, prob, policy)
    data = summarize(series)
    bins = reliability(y, prob)
    if not np.allclose(
        [bins["ece"], bins["brier"], average_precision_score(y, prob)],
        [data["ece"], data["brier"], data["ap"]],
        atol=1e-12,
        rtol=0,
    ):
        raise ValueError("Final metric cross-check failed")
    positive = y == 1
    lengths = np.array([len(r.text) for r in rows])
    errors = []
    for mask in (lengths <= 80, (lengths > 80) & (lengths <= 320), lengths > 320):
        errors.append(
            {
                "n": int(mask.sum()),
                "fp": int((mask & ~positive & (prob >= 0.5)).sum()),
                "fn": int((mask & positive & (prob < 0.5)).sum()),
                "false_flags": int((mask & ~positive & (actions == "flag")).sum()),
                "passed_positive": int((mask & positive & (actions == "pass")).sum()),
            }
        )
    review = actions == "review"
    projected = [
        {
            "prevalence": prior,
            "review_per_1000": float(
                1000 * (prior * review[positive].mean() + (1 - prior) * review[~positive].mean())
            ),
        }
        for prior in priors
    ]

    def grid(mask: np.ndarray[Any, Any]) -> list[int]:
        counts = int(mask.sum()) - np.searchsorted(np.sort(prob[mask]), np.arange(101) / 100)
        return [int(x) for x in counts]

    reasons = {k: "Zero denominator" for k, v in data.items() if v is None}
    if "flag_tp" not in data:
        reasons["flags"] = next(iter(policy.values())).reason or "Disabled"
        reasons["false_alarms_per_1000_ham"] = reasons["flags"]
    if task == "toxicity":
        reasons["missed_spam"] = reasons["false_alarms_per_1000_ham"] = "Spam-only measure"
    return {
        **data,
        "n": len(rows),
        "positive": int(y.sum()),
        "intervals": bands(series),
        "groups": len({r.group for r in rows}),
        "bins": bins["bins"],
        "tp": grid(positive),
        "fp": grid(~positive),
        "errors": errors,
        "projected": projected,
        "null_reasons": reasons,
        "flags": int((actions == "flag").sum()) if "flag_tp" in data else None,
        "combined": int((actions != "pass").sum()),
        "missed_spam": int(data["combined_fn"]) if task != "toxicity" else None,
        "false_alarms_per_1000_ham": 1000 * data["flag_fpr"] if "flag_fpr" in data else None,
        "decision_digest": fingerprint([actions.tolist(), (prob >= 0.5).tolist()]),
    }


def evaluate(
    task: Task,
    rows: list[Example],
    prob: Values,
    policy: dict[str, Policy],
    seed: int,
    priors: list[float],
) -> tuple[Table, Samples]:
    if not rows or len({r.uid for r in rows}) != len(rows) or prob.shape != (len(rows),):
        raise ValueError("Misaligned evaluation")
    action = decisions(rows, prob, policy)
    y = np.asarray([r.label for r in rows], dtype=float)
    language = np.asarray([r.language for r in rows])
    masks = {str(lang): language == lang for lang in sorted(set(language))}
    langs = list(masks)
    if len(langs) > 1:
        masks["pooled"] = np.ones(len(rows), dtype=bool)
    _, group = np.unique([r.group for r in rows], return_inverse=True)
    total = int(group.max()) + 1
    samples: Samples = {}
    results = {}
    for lang, mask in masks.items():
        if set(y[mask]) != {0, 1}:
            raise ValueError("Both classes required for final evaluation")
        rules = policy if lang == "pooled" else {lang: policy[lang]}
        compute = ratios(
            y[mask], prob[mask], action[mask], all(p.high is not None for p in rules.values())
        )
        parts = [compute(np.ones((1, int(mask.sum()))))]
        rng = np.random.default_rng(seed)
        for start in range(0, REPEATS, 32):
            draws = rng.integers(0, total, size=(min(32, REPEATS - start), total))
            counts = np.asarray([np.bincount(d, minlength=total) for d in draws], dtype=float)
            parts.append(compute(counts[:, group[mask]]))
        series = {key: np.concatenate([block[key] for block in parts]) for key in parts[0]}
        samples[lang] = series
        subset = [r for r in rows if lang == "pooled" or r.language == lang]
        results[lang] = details(task, subset, prob[mask], rules, series, priors)
    if len(langs) > 1:
        # Means summarize rates. Counts and curves belong to actual populations.
        macro = {
            k: np.mean([samples[lang][k] for lang in langs], axis=0)
            for k in samples["pooled"]
            if k not in ("n", "review", "positive") and not k.endswith(("_tp", "_tn", "_fp", "_fn"))
        }
        samples["macro"] = macro
        results["macro"] = {**summarize(macro), "intervals": bands(macro), "languages": langs}
    return results, samples


def quality(test: Table, rule: Table) -> Table:
    key = rule["metric"]
    lang = rule["slice"]
    candidate = test[rule["candidate"]][lang][key]
    baseline = test[rule["baseline"]][lang][key]
    if not np.isfinite([candidate, baseline]).all() or candidate < max(
        rule["floor"], baseline - rule["max_loss"]
    ):
        raise ValueError("Primary quality regression relative to frozen baseline")
    return {"candidate": candidate, "baseline": baseline, "difference": candidate - baseline}
