import unicodedata

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from spamshield.calibration import Policy
from spamshield.neutral import MENTIONS, fixtures, neutral
from spamshield.partitions import Example
from spamshield.records import canonical, fingerprint
from spamshield.robustness import edit, interval, paired
from spamshield.stress import evaluate_edits


def examples() -> list[Example]:
    return [
        Example(
            uid=fingerprint(i),
            # Each group shares a label and spans both languages.
            group=fingerprint(i // 2),
            text=f"synthetic row {i}",
            language="en" if i % 2 else "de",
            label=1 if (i // 2) % 2 else 0,
        )
        for i in range(12)
    ]


def test_single_edits() -> None:
    assert edit("Übung hallo", "typo") == "Üubng hallo"
    assert edit("¡sí!", "typo") == "¡sí!"
    changed = edit("🌐 One two", "unicode")
    assert changed == "🌐 Ｏne two"
    assert unicodedata.normalize("NFKC", changed) == "🌐 One two"
    assert edit("a b c", "spacing") == "a  b c"
    assert edit("a", "spacing") == "a"


def test_whole_group_bootstrap_with_ties_matches_sklearn() -> None:
    rows = examples()
    rules: dict[str, Policy] = {k: Policy(task="sms", low=0.5, high=0.85) for k in ("en", "de")}
    original = np.array([0.3, 0.1, 0.5, 0.6, 0.3, 0.8, 0.5, 0.7, 0.1, 0.2, 0.7, 0.9])
    edited = 1 - original
    observed = paired(rows, original, edited, rules, 42, 101)
    assert paired(rows, original, edited, rules, 42, 101) == observed
    y = np.array([r.label for r in rows])
    draws = np.random.default_rng(42).integers(0, 6, (101, 6))
    groups = sorted({r.group for r in rows})
    changes = []
    for draw in draws:
        take = [i for group in draw for i, row in enumerate(rows) if row.group == groups[group]]
        if len(set(y[take])) == 1:
            continue
        changes.append(
            average_precision_score(y[take], edited[take])
            - average_precision_score(y[take], original[take])
        )
    effect = observed["pooled"]["delta"]["ap"]
    assert effect["undefined"] == 101 - len(changes) > 0
    assert effect["ci95"] == pytest.approx(np.quantile(np.array(changes), [0.025, 0.975]))
    assert observed["pooled"]["original"]["combined_recall"] == 1.0
    assert observed["macro"]["edited"]["ap"] == pytest.approx(
        (observed["en"]["edited"]["ap"] + observed["de"]["edited"]["ap"]) / 2
    )
    assert observed["pooled"]["groups"] == 6
    identical = paired(rows, original, original, rules, 42, 32)
    assert identical["macro"]["delta"]["ap"]["ci95"] == [0, 0]
    assert interval(np.array([np.nan])) == {"undefined": 1, "ci95": None}


def test_misalignment_and_bad_probabilities() -> None:
    rows = examples()
    rules: dict[str, Policy] = {
        k: Policy(task="toxicity", low=0.3, high=None, reason="Review") for k in MENTIONS
    }
    score = np.zeros(len(rows))
    with pytest.raises(ValueError, match="aligned"):
        paired(rows, score, score[:1], rules, 42)
    with pytest.raises(ValueError, match="finite"):
        paired(rows, score, score + np.nan, rules, 42)
    with pytest.raises(ValueError, match="Both classes"):
        paired(rows[:2], score[:2], score[:2], rules, 42)
    with pytest.raises(ValueError, match="Decision mismatch"):
        evaluate_edits("toxicity", rows, score + 0.3, lambda _: score + 0.299999, rules, 42)


def test_neutral_pairs_are_synthetic_and_aggregated() -> None:
    rules: dict[str, Policy] = {
        k: Policy(task="toxicity", low=0.3, high=None, reason="Review") for k in MENTIONS
    }
    for lang in MENTIONS:
        rows = fixtures(lang)
        assert len({r.uid for r in rows}) == 48
        assert {r.language for r in rows} == {lang} and {r.label for r in rows} == {0}
        assert len({r.group for r in rows}) == 8
    summary = neutral(lambda rows: np.array([float("LGBTQ" in r.text) for r in rows]), rules, 42)
    assert summary["pairs"] == 120 and summary["synthetic"]
    assert summary["pooled"]["decision_change"] == pytest.approx(0.2)
    assert summary["macro"]["paired_mean_shift"]["ci95"] == pytest.approx([0.2, 0.2])
    assert b"LGBTQ" not in canonical(summary)
