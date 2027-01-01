import json
from pathlib import Path
from typing import Any

import pytest

from deployment.compare_replay import compare
from deployment.evidence import PUBLIC, verify
from deployment.reproduce import STEPS, check_history, pending
from spamshield.records import fingerprint, sha


@pytest.mark.parametrize("change", ["seconds", "step", "gpu", "input", "error", "replay"])
def test_published_receipt_rejects_tampering(change: str) -> None:
    receipt = json.loads(PUBLIC.read_bytes())
    verify(receipt)
    sms = receipt["comparison"]["tasks"]["sms"]
    if change == "seconds":
        receipt["steps"][0]["seconds"] += 1
        with pytest.raises(ValueError, match="checksum"):
            verify(receipt)
        return
    if change == "step":
        receipt["steps"].pop()
    elif change == "gpu":
        receipt["hardware"]["cuda"]["gpu"] = "different"
    elif change == "input":
        del receipt["inputs"]["configs/freeze.json"]
    elif change == "error":
        sms["max_abs_error"] = receipt["comparison"]["tolerance"] * 2
    else:
        sms["replay"] = sms["initial"]
    del receipt["checksum"]
    receipt["checksum"] = fingerprint(receipt)
    with pytest.raises(ValueError, match="incomplete|comparison"):
        verify(receipt)


def test_reproduction_checks_every_decision_and_nested_metric() -> None:
    ref = {
        "split": "original",
        "en": {"decision_digest": "same", "interval": [0.11, 0.12], "n": 100},
    }
    changed = {
        "split": "original",
        "en": {"decision_digest": "same", "interval": [0.11, 0.120001], "n": 100},
    }
    result = compare(ref, changed, 0.00002)
    assert result["decision_digests_matched"] == 1 and not result["mismatches"]
    assert result["max_abs_error"] == pytest.approx(0.000001)
    invalid = {
        "split": "new",
        "en": {"decision_digest": "different", "interval": [0.11, 0.121], "n": 99},
    }
    result = compare(ref, invalid, 0.00002)
    assert set(result["mismatches"]) == {"/en/n", "/en/decision_digest", "/en/interval/1", "/split"}
    for record in ({"split": "original"}, {**ref, "unexpected": None}):
        assert compare(ref, record, 0.00002)["mismatches"]


def test_no_silent_skips_or_stale_resume(tmp_path: Path) -> None:
    p = tmp_path / "proof"
    p.write_text("completed")
    one = {"status": 0, "name": STEPS[0], "evidence": {"proof": sha(p)}}
    current = {"device": "cuda:0", "code": "a"}
    state: dict[str, Any] = {"identity": current, "steps": [one]}
    check_history(state, current, tmp_path)
    for altered in ({"device": "cpu", "code": "a"}, {"device": "cuda:0", "code": "b"}):
        with pytest.raises(ValueError):
            check_history(state, altered, tmp_path)
    edits: dict[str, Any]
    for edits in ({"status": 1}, {"name": STEPS[1]}, {"evidence": {}}):
        with pytest.raises(ValueError):
            check_history({**state, "steps": [{**one, **edits}]}, current, tmp_path)
    p.write_text("different")
    with pytest.raises(ValueError, match="evidence"):
        check_history(state, current, tmp_path)


def test_resume_isolated_between_students(tmp_path: Path) -> None:
    pointers = [
        tmp_path / "training" / name / "student" / "latest.json" for name in ("sms", "email")
    ]
    for item in pointers:
        item.parent.mkdir(parents=True)
        item.write_text("{}")
    known = {str(pointers[0].relative_to(tmp_path))}
    assert pending(tmp_path, "student-email", known) == [pointers[1]]
    assert pending(tmp_path, "teacher", known) == []
    assert "notebook" in STEPS and STEPS.index("notebook") < STEPS.index("evaluate")
    assert STEPS[-1] == "compare-replay" and len(STEPS) == len(set(STEPS))
