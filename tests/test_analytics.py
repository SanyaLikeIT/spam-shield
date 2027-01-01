import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from spamshield.analytics import PIN, PUBLIC, summarize
from spamshield.inference import Choice, Message, Runtime
from spamshield.partitions import TASKS, Example, split_key
from spamshield.records import fingerprint, sha
from spamshield.settings import Execution
from spamshield.vault import PROJECT


def row(i: int, length: int = 6) -> Example:
    return Example(
        uid=fingerprint(i),
        group=fingerprint(i // 2),
        language="en",
        label=1 if i % 2 else 0,
        text="x" * length,
    )


def test_tied_cutoff_bootstrap_and_absent_classes() -> None:
    rows = [row(i, 40 * (i + 1)) for i in range(10)]
    values = np.asarray([0.0, 0.0, 0.49, 0.49, 0.5, 0.5, 0.8, 0.8, 1.0, 1.0])
    result = summarize(rows, values, 42)
    assert result == summarize(rows, values, 42)
    assert result["groups"] == 5 and result["ap"] == 0.5
    assert result["ap_interval"] == {"ci95": [0.5, 0.5], "undefined": 0}
    assert [result["tp"][i] for i in [0, 49, 50, 51, 100]] == [5, 4, 3, 2, 1]
    assert result["tp"] == result["fp"]
    assert sum(e["fp"] for e in result["errors"]) == 3
    assert sum(e["fn"] for e in result["errors"]) == 2
    assert any(b["n"] == 0 and b["observed"] is None for b in result["bins"])
    for inputs, scores in [
        ([], []),
        ([row(0)], [0.2]),
        (rows, values[:-1]),
        (rows, np.full(10, np.nan)),
    ]:
        with pytest.raises(ValueError):
            summarize(inputs, np.asarray(scores, dtype=float), 42)


def test_offline_corpus_lengths_are_separate_from_request_limits(local_models: Path) -> None:
    runtime = Runtime(Execution(42, 2, 0))
    model = runtime.get(Choice(task="sms", model="test_svc", device="cpu"))
    long = row(1, 18000)
    with pytest.raises(ValidationError):
        Message(text=long.text, language="en")
    assert (
        model.probability([long])[0]
        == model.probability([Message(text=long.text[:4096], language="en")])[0]
    )
    runtime.unload()


def test_published_development_versions_and_counts() -> None:
    assert sha(PUBLIC) == PIN.read_text().strip()
    data = json.loads(PUBLIC.read_bytes())
    assert [d["task"] for d in data] == list(TASKS)
    for task, entry in zip(TASKS, data, strict=True):
        assert entry["split"] == split_key(task) and entry["partition"] == "dev"
        sources = json.loads((PROJECT / "configs/sources" / (task + ".json")).read_bytes())
        (primary,) = [
            v for v in sources.values() if isinstance(v, dict) and v.get("purpose") == "primary"
        ]
        assert entry["source"] == {k: primary[k] for k in ("name", "revision", "sha256")}
        assert entry["bootstrap"] >= 1000
        assert {k["strategy"] for k in entry["active"]["points"]} == {"random", "entropy"}
        assert len(entry["active"]["seeds"]) == 3
        assert {s["language"] for s in entry["slices"]} == (
            {"en", "es", "de"} if task == "toxicity" else {"en"}
        )
        assert entry["slices"] and any(s["model"] == "selected" for s in entry["slices"])
        for s in entry["slices"]:
            assert len(s["version"]) == 64 and s["p95"] >= s["p50"] > 0
            assert s["n"] == sum(b["n"] for b in s["bins"]) == sum(e["n"] for e in s["errors"])
            assert 0 < s["groups"] <= s["n"]
            assert s["tp"][0] == s["positive"] and s["fp"][0] == s["n"] - s["positive"]
            assert not {"text", "uid", "row_id", "messages", "predictions", "labels"} & s.keys()
            for key in ("ap_interval", "brier_interval"):
                lo, hi = s[key]["ci95"]
                assert 0 <= lo <= hi <= 1 and 0 <= s[key]["undefined"] < entry["bootstrap"]
