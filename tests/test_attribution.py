from functools import partial

import numpy as np
import pytest

from spamshield.attribution import contributions, local_effects, mask_variants
from spamshield.calibration import Calibration, Values
from spamshield.linear import Bundle, Options, export, fit_views
from spamshield.partitions import Example
from spamshield.records import canonical, fingerprint


def example(i: int) -> Example:
    return Example(
        uid=fingerprint(i),
        text="morning train " + ("orange kite" if i % 2 else "blue arch"),
        language="en",
        label=1 if i % 2 else 0,
        group=fingerprint(i),
    )


def probability(model: Bundle, texts: list[str]) -> Values:
    mapping = Calibration(
        method="platt",
        kind="margin" if model.method == "svc" else "logit",
        slope=1.2,
        intercept=-0.2,
    )
    return mapping.predict(model.score(texts))


def test_signed_reconstruction_for_all_views_and_methods() -> None:
    rows = [example(i) for i in range(32)]
    options = Options(min_df=1)
    for fit in fit_views(rows[:24], rows[24:], options, 42):
        model = export(fit, "sms", fingerprint("split"), 42, options)
        if fit.method == "dummy":
            with pytest.raises(ValueError, match="supported"):
                contributions(model, rows[0].text)
            continue
        if fit.method == "nb":
            nb = fit.pipeline.named_steps.model
            np.testing.assert_array_equal(
                model.weights, nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
            )
            assert model.bias == pytest.approx(nb.class_log_prior_[1] - nb.class_log_prior_[0])
        for row, expected in zip(rows[24:], fit.scores, strict=True):
            result = contributions(model, row.text, top=2)
            assert result["margin"] == pytest.approx(expected, abs=1e-6)
            total = sum(v["value"] for v in result["effects"]) + result["remainder"]
            assert total + result["intercept"] == pytest.approx(expected, abs=1e-6)
            assert len(result["effects"]) <= 2
        assert contributions(model, "☃")["margin"] == pytest.approx(model.bias)
        text = "morning train orange kite name@example.invalid 5550123"
        local = local_effects(text, partial(probability, model))
        assert local["shap"]["base"] + sum(local["shap"]["effects"]) == pytest.approx(
            probability(model, [text])[0]
        )
        assert np.isfinite(local["lime"]["weighted_rmse"])
        encoded = canonical([local, contributions(model, text)])
        for term in (b"example", b"orange", b"train", b"5550123"):
            assert term not in encoded


def test_exact_interaction_allocation_and_lime_signed_fit() -> None:
    def interaction(variants: list[str]) -> Values:
        return np.array([0.6 if "north" in t and "south" in t else 0.1 for t in variants])

    result = local_effects("north south", interaction)
    assert result["shap"]["effects"] == pytest.approx([0.25, 0.25])

    def additive(variants: list[str]) -> Values:
        assert len(variants) == 64
        return np.array([0.5 + 0.2 * ("north" in t) - 0.1 * ("south" in t) for t in variants])

    text = "north south third fourth fifth sixth seventh"
    result = local_effects(text, additive)
    assert result["spans"][-1][1] == len(text)
    assert result["shap"]["effects"] == pytest.approx([0.2, -0.1, 0, 0, 0, 0])
    assert result["lime"]["effects"] == pytest.approx(result["shap"]["effects"], abs=0.001)
    assert result["lime"]["weighted_rmse"] < 0.001
    assert result["lime"]["prediction"] == pytest.approx(0.6, abs=0.001)


@pytest.mark.parametrize("text", [" ", "a" * 4097])
def test_bad_neighborhood(text: str) -> None:
    with pytest.raises(ValueError, match="4096"):
        local_effects(text, lambda items: np.zeros(len(items)))


@pytest.mark.parametrize("invalid", [[0.0], [1.01, 0.0], [np.nan, 0.1]])
def test_bad_probabilities(invalid: list[float]) -> None:
    with pytest.raises(ValueError, match="probability"):
        local_effects("sample", lambda items: np.array(invalid))


def test_distinct_masked_positions_and_bounds() -> None:
    ids = [2, *range(5, 65), 3]
    special = {0, 1, 2, 3, 4}
    positions, variants = mask_variants(ids, special, 4, 12)
    assert len(set(positions)) == 12 and positions[0] == 1 and positions[-1] == 60
    assert variants[0] == ids
    for pos, probe in zip(positions, variants[1:], strict=True):
        assert probe[pos] == 4
        assert [i for i, t in enumerate(probe) if t != ids[i]] == [pos]
    for budget in (0, 13):
        with pytest.raises(ValueError, match="budget"):
            mask_variants(ids, special, 4, budget)
    with pytest.raises(ValueError, match="maskable"):
        mask_variants([2, 3], special, 4, 12)
    with pytest.raises(ValueError, match="Unsupported"):
        mask_variants(ids, special, 9, 12)


def test_shap_matches_independent_permutation_average_on_nonlinear_model() -> None:
    from itertools import permutations

    def predict(items: list[str]) -> Values:
        return np.array(
            [
                0.1
                + 0.1 * ("a" in item)
                + 0.2 * ("b" in item and "d" in item)
                + 0.5 * all(letter in item for letter in "abc")
                for item in items
            ]
        )

    result = local_effects("a b c d", predict)
    expected = []
    for order in permutations(range(4)):
        effects = np.zeros(4)
        present = ""
        for position in order:
            updated = present + "abcd"[position]
            old, new = predict([present, updated])
            effects[position] = new - old
            present = updated
        expected.append(effects)
    np.testing.assert_allclose(result["shap"]["effects"], np.mean(expected, axis=0))
