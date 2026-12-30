import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from spamshield.calibration import (
    Calibration,
    Policy,
    binary_scores,
    calibrate,
    choose,
    evaluate,
    fit_calibration,
    reliability,
)
from spamshield.decisions import _load_scores, chart
from spamshield.partitions import Example
from spamshield.records import fingerprint


def test_binary_logit_link_and_monotonic_calibrators() -> None:
    x = np.array([-5.0, -2.0, -1.0, 1.0, 2.0, 5.0])
    y = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0])
    logits = np.column_stack([np.ones(len(x)), x + 1])
    np.testing.assert_array_equal(binary_scores(logits), x)
    with pytest.raises(ValueError):
        binary_scores(logits[:, :1])
    temperature = fit_calibration(y, x, "logit", "temperature")
    assert temperature.intercept == 0.0 and temperature.slope > 0
    assert np.all(np.diff(temperature.predict(x)) > 0)
    assert np.isfinite(temperature.predict(np.array([-1e4, 1e4]))).all()
    raw = fit_calibration(y, x, "logit", "raw")
    assert raw.predict(np.array([0.0]))[0] == 0.5
    with pytest.raises(ValueError, match="Margins"):
        fit_calibration(y, x, "margin", "raw")
    with pytest.raises(ValueError, match="Platt"):
        fit_calibration(y, x, "margin", "temperature")
    with pytest.raises(ValueError, match="classes"):
        fit_calibration(y * 0, x, "margin", "platt")
    with pytest.raises(ValueError):
        fit_calibration(y, np.full_like(x, np.nan), "logit", "platt")


def test_crossfit_selection_does_not_depend_on_dev(tmp_path: Path) -> None:
    x = np.array([-2.0, 2.0, -1.0, 1.0, -3.0, 3.0])
    y = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    fold_ids = np.array([0, 0, 1, 1, 2, 2])
    a, curves = calibrate(y, x, fold_ids, "logit", y, x)
    b, _ = calibrate(y, x, fold_ids, "logit", 1 - y, -x)
    assert a == b
    assert set(curves["methods"]) == {"platt", "raw", "temperature"}
    mapping, svc = calibrate(y, x, fold_ids, "margin", y, x)
    assert mapping.method == "platt" and set(svc["methods"]) == {"platt"}
    assert svc["raw_probability_unavailable"]
    assert Calibration.model_validate_json(mapping.model_dump_json()) == mapping
    with pytest.raises(ValueError, match="assignments"):
        calibrate(y, x, fold_ids * 0, "margin", y, x)
    path = tmp_path / "reliability.png"
    chart(path, "sms", svc, curves)
    with Image.open(path) as figure:
        assert figure.width > 1000 and figure.height > 400
        figure.verify()


def test_reliability_uses_bin_boundaries_and_empty_counts() -> None:
    y = np.array([0.0, 1.0, 1.0])
    p = np.array([0.0, 0.5, 1.0])
    stats = reliability(y, p, 4)
    assert stats["brier"] == pytest.approx(0.25 / 3)
    assert stats["ece"] == pytest.approx(0.5 / 3)
    assert [b["n"] for b in stats["bins"]] == [1, 0, 1, 1]
    assert stats["bins"][1]["observed"] is None
    empty = reliability(y[:0], p[:0])
    assert empty["ece"] is None and empty["brier"] is None
    with pytest.raises(ValueError):
        reliability(y, p + 1)


def test_precision_equality_ties_and_minimum_review_queue() -> None:
    y = np.array([1] * 49 + [0] + [1] * 3 + [0] * 4, dtype=float)
    p = np.array([0.9] * 50 + [0.5] * 3 + [0.5] * 2 + [0.3] * 2)
    policy = choose("sms", y, p)
    assert policy.high == 0.9 and policy.low == 0.5
    assert policy.decide(0.9) == "flag"
    assert policy.decide(0.5) == "review"
    assert policy.decide(0.499999) == "pass"
    result = evaluate(policy, y, p)
    assert result["flags"]["precision"] == 0.98
    assert result["combined"]["recall"] == 1.0 and result["review"] == 5
    assert result["half"]["positive"] == 55
    assert choose("sms", y[::-1], p[::-1]) == policy
    with pytest.raises(ValueError):
        policy.decide(float("nan"))
    with pytest.raises(ValueError):
        Policy(task="sms", low=0.8, high=0.6)


def test_high_recall_and_disabled_flags() -> None:
    y = np.array([1.0] * 30 + [1.0] * 10 + [0.0] * 4)
    p = np.array([0.9] * 30 + [0.8] * 10 + [0.7] * 4)
    high = choose("email", y, p)
    assert high.high == high.low == 0.8
    assert high.decide(0.8) == "flag"
    assert choose("email", y[:30], p[:30]).high == 0.9
    small = choose("sms", y[:29], p[:29])
    assert small.high is None and small.low == 0.9 and small.reason
    assert small.decide(0.9) == "review"
    all_ham = choose("sms", y * 0, p)
    assert all_ham.high is None and all_ham.low is None
    assert evaluate(all_ham, y * 0, p)["flags"]["precision"] is None
    assert evaluate(all_ham, y * 0, p)["combined"]["recall"] is None
    assert choose("email", y[:0], p[:0]).reason == "Empty dev slice"
    assert evaluate(all_ham, y[:0], p[:0])["review_fraction"] is None
    toxic = choose("toxicity", y, p)
    assert toxic.high is None and toxic.decide(1.0) == "review"


def test_reject_reordered_or_invalid_oof(tmp_path: Path) -> None:
    rows = [
        Example(
            uid=fingerprint(i),
            language="en",
            label=1 if i % 2 else 0,
            text="fixture",
            group=fingerprint(i),
        )
        for i in range(24)
    ]
    (tmp_path / "comparison.json").write_text("{}")
    path = tmp_path / "oof.json"
    path.write_text('{"order":"wrong"}')
    with pytest.raises(ValueError, match="order"):
        _load_scores(tmp_path, "search", rows, 42)
    path.write_text(
        json.dumps(
            {"order": fingerprint([r.uid for r in rows]), "scores": [], "fold_ids": [0] * 24}
        )
    )
    with pytest.raises(ValueError, match="folds"):
        _load_scores(tmp_path, "search", rows, 42)
