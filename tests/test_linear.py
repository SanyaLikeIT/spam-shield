from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from spamshield.classic import compare, fold_quality, language_ap, winner
from spamshield.linear import (
    METHODS,
    VIEWS,
    Bundle,
    Options,
    check_classes,
    export,
    fit_views,
    load_bundle,
    sparse,
)
from spamshield.partitions import Example
from spamshield.records import fingerprint, save, sha


def sample(i: int) -> Example:
    label = 1 if (i // 2) % 2 else 0
    return Example(
        uid=fingerprint(i),
        language="en",
        label=1 if label else 0,
        group=fingerprint(i // 2),
        text=("orange sunrise " if label else "blue evening ") + chr(97 + i // 2) * 3,
    )


def test_all_classifiers_and_reconstructed_margins(tmp_path: Path) -> None:
    train = [sample(i) for i in range(32)]
    held = [sample(i) for i in range(32, 40)]
    options = Options(min_df=1, max_features=128)
    seed = 42
    key = fingerprint("split")
    names = set()
    texts = [r.text for r in held]
    for fit in fit_views(train, held, options, seed):
        model = export(fit, "sms", key, seed, options)
        names.add(fit.name)
        assert not any("qqq" in token for d in model.dictionaries for token in d.terms)
        assert fit.width <= len(model.dictionaries) * options.max_features
        x = sparse(fit.pipeline.named_steps.tfidf.transform(texts))
        assert x.dtype == np.float32 and isinstance(x, csr_matrix)
        assert np.array_equal(fit.pipeline.predict(texts), fit.scores > 0)
        if fit.method != "dummy":
            assert np.array_equal(fit.scores > 0, [r.label for r in held])
        if fit.method in {"svc", "logistic"}:
            assert fit.iterations is not None and fit.iterations > 0
        path = tmp_path / f"{fit.name}.json"
        save(path, model)
        restored = load_bundle(path, sha(path), "sms", key)
        np.testing.assert_allclose(restored.score(texts), fit.scores, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(restored.score(texts[:1]), fit.scores[:1], rtol=1e-6, atol=1e-6)
    assert names == {f"{v}_{m}" for v in VIEWS for m in METHODS}


def test_incompatible_inputs(tmp_path: Path) -> None:
    data = [sample(i) for i in range(20)]
    with pytest.raises(ValueError, match="classes"):
        list(fit_views(data[:2], data[2:], Options(), 42))
    with pytest.raises(ValueError, match="order"):
        check_classes(SimpleNamespace(classes_=[1, 0]))
    with pytest.raises(ValueError, match="sparse"):
        sparse(np.zeros((1, 1), dtype=np.float32))
    with pytest.raises(ValueError, match="sparse"):
        sparse(csr_matrix((2, 2), dtype=np.float64))
    fit = next(fit_views(data[:16], data[16:], Options(), 42))
    key = fingerprint("split")
    model = export(fit, "sms", key, 42, Options())
    item = tmp_path / "bundle.json"
    save(item, model)
    digest = sha(item)
    with pytest.raises(ValueError, match="provenance"):
        load_bundle(item, digest, "email", key)
    with pytest.raises(ValueError, match="provenance"):
        load_bundle(item, digest, "sms", "0" * 64)
    item.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        load_bundle(item, digest, "sms", key)
    with pytest.raises(ValueError, match="dimensions"):
        Bundle.model_validate({**model.model_dump(), "weights": [1.0]})
    with pytest.raises(ValueError):
        Bundle.model_validate({**model.model_dump(), "bias": float("inf")})


def test_cv_overlap_reproducibility_and_selection() -> None:
    rows = [sample(i) for i in range(48)]
    grouped, scores, _ = compare(rows, 42, "grouped", Options(), ("word",))
    repeated, again, _ = compare(rows, 42, "grouped", Options(), ("word",))
    random, _, _ = compare(rows, 42, "random", Options(), ("word",))
    assert grouped == repeated and scores == again
    assert sum(o["rows"] for o in grouped["overlap"]) == 0
    assert sum(o["rows"] for o in random["overlap"]) > 0
    assert all(len(s) == len(rows) for s in scores.values())
    assert winner(grouped, "sms") != "word_dummy"
    assert grouped["models"][winner(grouped, "sms")]["mean_ap"] == 1.0


def test_language_specific_scores() -> None:
    rows = [
        sample(0),
        sample(2),
        sample(4).model_copy(update={"language": "es"}),
        sample(6).model_copy(update={"language": "es"}),
    ]
    scores = np.asarray([0.0, 1.0, 1.0, 0.0])
    assert language_ap(rows, scores) == {"en": 1.0, "es": 0.5}
    with pytest.raises(ValueError, match="classes"):
        language_ap(rows[:-1], scores[:-1])
    with pytest.raises(ValueError, match="aligned"):
        language_ap(rows, scores[:1])


def test_language_mean_macro_f1_drives_toxicity_selection_only() -> None:
    rows = [sample(i) for i in range(4)] + [
        sample(i).model_copy(update={"language": "es"}) for i in (4, 6)
    ]
    # English is perfect. Both Spanish predictions tie at zero and select class zero.
    quality = fold_quality(rows, np.array([-1.0, -0.5, 0.5, 1.0, 0.0, 0.0]))
    assert quality["macro_f1_by_language"]["es"] == pytest.approx(1 / 3)
    assert quality["macro_f1_by_language"]["en"] == 1
    assert quality["macro_f1"] == pytest.approx(2 / 3)
    assert quality["pooled_macro_f1"] != pytest.approx(quality["macro_f1"])
    ranking = {
        "models": {
            "ap_leader": {"mean_ap": 0.9, "mean_macro_f1": 0.5},
            "f1_leader": {"mean_ap": 0.7, "mean_macro_f1": 0.8},
        }
    }
    assert winner(ranking, "toxicity") == "f1_leader"
    assert winner(ranking, "sms") == winner(ranking, "email") == "ap_leader"
