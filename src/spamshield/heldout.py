"""Calibration from a reserved training fold and development-only policy selection."""

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from .calibration import Policy, Values, calibrate, evaluate, reliability
from .classic import language_ap
from .decisions import policies
from .grouping import grouped_folds
from .partitions import Example
from .records import Task, fingerprint


def assess(
    task: Task,
    calibration: list[Example],
    dev: list[Example],
    scores: Values,
    dev_scores: Values,
    seed: int,
    *,
    english_only: bool = False,
) -> dict[str, Any]:
    if {r.group for r in calibration} & {r.group for r in dev}:
        raise ValueError("Calibration and dev groups overlap")
    if english_only and (task != "toxicity" or any(r.language != "en" for r in calibration)):
        raise ValueError("Transfer requires English-only calibration")
    y = np.asarray([r.label for r in calibration], dtype=np.float64)
    dev_y = np.asarray([r.label for r in dev], dtype=np.float64)
    fold_ids = np.full(len(y), -1, dtype=np.int64)
    for k, indices in enumerate(grouped_folds(calibration, seed, 3)):
        fold_ids[indices] = k
    mapping, info = calibrate(y, scores, fold_ids, "logit", dev_y, dev_scores)
    probabilities = mapping.predict(dev_scores)
    languages = language_ap(dev, dev_scores)
    eligible = [i for i, r in enumerate(dev) if not english_only or r.language == "en"]
    source = policies(task, [dev[i] for i in eligible], probabilities[eligible], seed)
    for lang in languages:
        if lang not in source:
            indices = [i for i, r in enumerate(dev) if r.language == lang]
            rule = Policy.model_validate(source["en"]["policy"])
            source[lang] = {
                "policy": rule.model_dump(),
                "dev": evaluate(rule, dev_y[indices], probabilities[indices]),
                "reliability": reliability(dev_y[indices], probabilities[indices]),
            }
        transfer = english_only and lang != "en"
        source[lang].update(
            regime="zero_shot" if transfer else "supervised",
            policy_language="en" if transfer else lang,
            ap=languages[lang],
        )
    return {
        "calibration": info,
        "languages": source,
        "ap": {
            **languages,
            "macro": float(np.mean(list(languages.values()))),
            "pooled": float(average_precision_score(dev_y, dev_scores)),
        },
        "dev_order": fingerprint([r.uid for r in dev]),
        "calibration_order": fingerprint([r.uid for r in calibration]),
    }
