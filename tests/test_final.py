from pathlib import Path
from typing import Any

import numpy as np
import pytest

from spamshield.calibration import Policy
from spamshield.evaluation import _corpora
from spamshield.final_stats import difference, evaluate, quality
from spamshield.freeze import check_frozen, expected, protocol, read_freeze, write_once
from spamshield.partitions import TASKS, Example
from spamshield.records import fingerprint
from spamshield.settings import Execution


def rows(lang: str = "en") -> list[Example]:
    return [
        Example(
            uid=fingerprint([i, lang]),
            text="Synthetic sample",
            group=fingerprint(i // 2),
            language="en" if lang == "en" else "es",
            label=0 if i < 2 else 1,
        )
        for i in range(4)
    ]


def test_freeze_is_required_and_write_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "freeze.json"
    monkeypatch.setattr("spamshield.evaluation.LOCK", path)
    with pytest.raises(PermissionError, match="freeze"):
        _corpora({}, Execution(42, 2, 0), False)
    write_once(path, b"{}")
    with pytest.raises(FileExistsError):
        write_once(path, b"altered")
    path.with_suffix(".sha256").write_text("0" * 64)
    with pytest.raises(PermissionError, match="freeze"):
        read_freeze(path)
    assert sum(len(expected(t)) for t in TASKS) == 53
    assert protocol()["resamples"] >= 1000


def test_replay_rejects_reselected_cutoffs() -> None:
    x: dict[str, Any] = {
        "studies": {"sms": "original"},
        "models": {"selected": {"family": "linear", "low": 0.2, "source": "original"}},
    }
    other = {**x, "studies": {"sms": "repeat"}}
    check_frozen(x, other, True)
    with pytest.raises(PermissionError):
        check_frozen(x, other, False)
    with pytest.raises(PermissionError):
        check_frozen(
            x, {**x, "models": {"selected": {**x["models"]["selected"], "low": 0.19}}}, True
        )


def test_grouped_intervals_and_fixed_actions() -> None:
    rules = {"en": Policy(task="sms", low=0.3, high=0.8)}
    p = np.asarray([0.1, 0.8, 0.3, 0.9])
    scores, draws = evaluate("sms", rows(), p, rules, 42, [0.01])
    s = scores["en"]
    assert s["half_tp"] == s["flag_tp"] == s["flag_fp"] == 1
    assert s["false_alarms_per_1000_ham"] == 500 and s["coverage"] == 0.75
    assert s["combined_recall"] == 1 and s["missed_spam"] == 0 and s["review"] == 1
    assert s["projected"][0]["review_per_1000"] == 5
    assert s["ap"] == pytest.approx(5 / 6)
    assert len(s["bins"]) == 10 and s["tp"][30] == 2 and s["fp"][80] == 1
    # Two homogeneous template groups. A draw omitting a class makes AP undefined.
    assert 400 < s["intervals"]["ap"]["undefined"] < 600
    assert difference(draws, draws)["en"]["intervals"]["ap"]["ci95"] == [0, 0]
    with pytest.raises(ValueError, match="Misaligned"):
        evaluate("sms", rows(), p[:-1], rules, 42, [])


def test_toxicity_has_no_automatic_flags() -> None:
    rules = {
        k: Policy(task="toxicity", low=0.4, high=None, reason="Review only") for k in ("es", "en")
    }
    scores, _ = evaluate(
        "toxicity",
        rows() + rows("es"),
        np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]),
        rules,
        42,
        [0.25],
    )
    assert scores["macro"]["ap"] == 1 and scores["pooled"]["ap"] < 1
    assert scores["pooled"]["flags"] is scores["pooled"]["missed_spam"] is None
    assert scores["en"]["half_precision"] is None and scores["en"]["null_reasons"]["half_precision"]
    assert scores["en"]["intervals"]["half_precision"] == {"ci95": None, "undefined": 1000}
    assert scores["es"]["null_reasons"]["flags"] == "Review only"


def test_reject_regression_even_above_quality_floor() -> None:
    rule = protocol()["quality"]["sms"]
    with pytest.raises(ValueError, match="regression"):
        quality({"selected.cpu": {"en": {"ap": 0.945}}, "char_svc.cpu": {"en": {"ap": 0.99}}}, rule)


def test_reader_revision_preserves_exact_pretest_source() -> None:
    import ast
    import hashlib
    import json

    from spamshield.freeze import LOCK, verified_dependencies
    from spamshield.vault import PROJECT

    hashes = json.loads(LOCK.read_bytes())["dependencies"]
    spec = json.loads((PROJECT / "configs/reader.json").read_bytes())
    reader = "src/spamshield/freeze.py"
    code = (PROJECT / reader).read_text()
    assert hashlib.sha256(code.encode()).hexdigest() == spec["release"]
    # Account for the release reader and the repeat-only JSON compatibility guard.
    formatted = (
        code[: code.index("def verified_dependencies(")] + code[code.index("def read_freeze(") :]
    ).replace(
        'not verified_dependencies(lock["dependencies"])', 'lock["dependencies"] != dependencies()'
    )
    formatted = formatted.replace(
        '        if repeat:\n            overview = replay_inventory(t, lock["tasks"][t], overview)\n',
        "",
    )
    assert hashlib.sha256(formatted.encode()).hexdigest() == spec["formatted"]
    i = formatted.index("    modules = ")
    j = formatted.index("    files = ", i)
    names = ast.literal_eval(formatted[i:j].split("=", 1)[1].strip())
    initial = formatted[:i] + "    modules = " + json.dumps(names) + "\n" + formatted[j:]
    assert ast.dump(ast.parse(initial)) == ast.dump(ast.parse(formatted))
    assert hashlib.sha256(initial.encode()).hexdigest() == spec["initial"] == hashes[reader]
    assert verified_dependencies(hashes)
    assert not verified_dependencies({**hashes, "src/spamshield/evaluation.py": "f" * 64})
    assert not verified_dependencies({**hashes, reader: "0" * 64})


def test_replay_default_option_recovers_only_matching_bundle(tmp_path: Path) -> None:
    import hashlib

    from spamshield.freeze import legacy_digest
    from spamshield.linear import Bundle, Dictionary, Options
    from spamshield.partitions import split_key
    from spamshield.records import canonical, save, sha

    path = tmp_path / "model.json"
    model = Bundle(
        task="sms",
        split=split_key("sms"),
        seed=42,
        method="svc",
        view="char",
        dictionaries=[Dictionary(block="char", terms=["cat"], idf=[1.0])],
        options=Options(),
        weights=[0.25],
        bias=-0.5,
    )
    old = model.model_dump()
    del old["options"]["masked"]
    original = hashlib.sha256(canonical(old) + b"\n").hexdigest()
    save(path, model)
    assert legacy_digest(path, sha(path), "sms") == original
    save(path, model.model_copy(update={"weights": [0.252]}))
    assert legacy_digest(path, sha(path), "sms") != original
    save(path, model.model_copy(update={"options": Options(masked=True)}))
    with pytest.raises(PermissionError, match="preprocessing"):
        legacy_digest(path, sha(path), "sms")
    with pytest.raises(ValueError, match="digest"):
        legacy_digest(path, "f" * 64, "sms")
