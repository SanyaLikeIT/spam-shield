from typing import Any

import numpy as np
import pytest

from spamshield.backbones import XLM, specification
from spamshield.batches import Inner
from spamshield.calibration import Policy
from spamshield.multilingual import ranking
from spamshield.partitions import Example, split_key
from spamshield.records import Run, Task, fingerprint
from spamshield.transformer import compatible, language_policies, languages


def fixture() -> Run:
    spec = specification(XLM)
    return Run(
        task="toxicity",
        stage="xlm_english",
        mode="fixture",
        seed=42,
        split=split_key("toxicity"),
        source_code=fingerprint("code"),
        software={},
        inputs={"backbone": fingerprint(spec.model_dump())},
        model_revisions={XLM: spec.revision},
        configuration={"english_only": True, "labels": ["non_toxic", "toxic"]},
    )


def rows(start: int) -> list[Example]:
    langs = ("en", "es", "de")
    return [
        Example.model_validate(
            {
                "uid": fingerprint(start + i),
                "group": fingerprint(start + i),
                "language": lang,
                "label": i % 2,
                "text": "blue kite",
            }
        )
        for i, lang in enumerate(langs * 2)
    ]


def test_transfer_keeps_folds_and_rejects_missing_classes() -> None:
    full = Inner(rows(0), rows(6), rows(12))
    limited = full.english()
    assert {r.language for r in limited.train + limited.validation + limited.calibration} == {"en"}
    assert set(limited.train) < set(full.train)
    assert set(limited.validation) < set(full.validation)
    assert set(limited.calibration) < set(full.calibration)
    assert limited.english() == limited
    with pytest.raises(ValueError, match="classes"):
        Inner(full.train[:1], full.validation, full.calibration).english()


def test_macro_and_pooled_ap_are_distinct() -> None:
    examples = rows(0)
    scores = np.asarray([0.0, 0.9, 0.2, 0.1, 0.8, 0.3])
    values = ranking(examples, scores)
    assert values["macro"] == values["en"] == values["es"] == values["de"] == 1.0
    assert values["pooled"] < 1.0
    order = [3, 0, 4, 5, 1, 2]
    assert ranking([examples[i] for i in order], scores[order]) == values
    use = [i for i, r in enumerate(examples) if r.language != "de"]
    with pytest.raises(ValueError, match="three evaluation"):
        ranking([examples[i] for i in use], scores[use])


def test_language_and_label_contract() -> None:
    run = fixture()
    assert compatible(run, "toxicity", "xlm_english") == XLM
    tasks: tuple[Task, ...] = ("sms", "email")
    for task in tasks:
        with pytest.raises(ValueError):
            compatible(run, task, "xlm_english")
    with pytest.raises(ValueError):
        compatible(run, "toxicity", "teacher")
    for labels in (["toxic", "non_toxic"], ["ham", "spam"]):
        changed = run.model_copy(update={"configuration": {"labels": labels, "english_only": True}})
        with pytest.raises(ValueError):
            compatible(changed, "toxicity", "xlm_english")
    assert languages("sms") == ("en",)
    rule = Policy(task="toxicity", low=0.4, high=None, reason="Review")
    entries: dict[str, Any] = {
        lang: {
            "policy": rule.model_dump(),
            "policy_language": "en",
            "regime": "supervised" if lang == "en" else "zero_shot",
        }
        for lang in languages("toxicity")
    }
    stats = {"languages": entries}
    assert language_policies(run, stats)["es"] == rule
    entries["es"]["policy"]["low"] = 0.2
    with pytest.raises(ValueError, match="language"):
        language_policies(run, stats)
    entries.pop("es")
    with pytest.raises(ValueError, match="language"):
        language_policies(run, stats)
