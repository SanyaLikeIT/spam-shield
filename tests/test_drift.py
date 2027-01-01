import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
from test_api import MARKER, PAYLOAD, client

from spamshield.drift import WINDOW, Reference, Window, compare, features
from spamshield.inference import Message, Prediction
from spamshield.partitions import split_key
from spamshield.records import sha
from spamshield.telemetry import Telemetry
from spamshield.vault import PROJECT


def test_exact_version_and_negative_reference() -> None:
    ref = Reference.load()
    assert ref.development == sha(PROJECT / "frontend/public/development.json")
    data = json.loads((PROJECT / "frontend/public/development.json").read_bytes())
    for p in ref.profiles:
        assert p.split == split_key(p.task)
        entry = next(d for d in data if d["task"] == p.task)
        matches = [
            s for s in entry["slices"] if s["version"] == p.version and s["device"] == p.device
        ]
        assert sum(s["n"] for s in matches) == sum(p.baseline["score"])
        assert [sum(s["bins"][i]["n"] for s in matches) for i in range(10)] == p.baseline["score"]
    p = ref.profiles[0]
    metric = Telemetry(ref)
    msg = Message(text=MARKER, language="en")
    unknown = Prediction(
        task=p.task,
        device=p.device,
        model=p.model,
        version="0" * 64,
        policy_version="0" * 64,
        language="en",
        score=0.3,
        label="ham",
        decision="pass",
        explanations=[],
        research_only=False,
    )
    metric.observe(msg, unknown)
    assert not any(w.n for w in metric.windows.values())
    text = metric.render().decode()
    assert MARKER not in text and "0" * 64 not in text and "spamshield_unmatched_total{" in text


def test_drift_boundaries() -> None:
    same = compare([256, 0], [256, 0])
    assert same and same.js == same.psi == 0 and not same.high
    shifted = compare([256, 0], [0, 256])
    assert shifted and shifted.js > 0.9 and shifted.high
    assert compare([256, 0], [0, 255]) is None
    with pytest.raises(ValueError):
        compare([1, 2], [-1, 4])
    with pytest.raises(ValueError):
        compare([1, 2], [1, 2, 3])
    assert features("x" * 80, "de") == {"length": 0, "language": 2, "digits": 0}
    assert features("4" * 161, "es") == {"length": 2, "language": 1, "digits": 3}


def test_alarm_hysteresis_and_recovery() -> None:
    ref = Reference.load()
    base = next(p for p in ref.profiles if p.task == "sms" and p.model == "selected")
    index = features("1" * 400, "en") | {"score": 9}
    window = Window(base)
    assert all(window.push(index) is None for _ in range(WINDOW - 1))
    first = window.push(index)
    assert first and first["length"].high and window.streak["length"] == 1
    for _ in range(WINDOW):
        window.push(index)
    assert window.streak["length"] == 2
    for i in range(WINDOW):
        window.push(
            {
                k: int(np.searchsorted(np.cumsum(bins), i * sum(bins) / WINDOW, side="right"))
                for k, bins in base.baseline.items()
            }
        )
    assert window.n == 0 and not any(window.streak.values())


def test_http_labels_and_loading(local_models: Path) -> None:
    async def run() -> None:
        async with client() as http:
            for i in range(5):
                assert (await http.get("/" + MARKER + str(i))).status_code == 404
                assert (
                    await http.post("/predict", json={**PAYLOAD, "model": MARKER + str(i)})
                ).status_code == 503
            for _ in range(2):
                assert (await http.post("/predict", json=PAYLOAD)).status_code == 200
            assert (await http.post("/batch", content=b"x" * (2**21 + 1))).status_code == 413
            rendered = (await http.get("/metrics")).text
            assert MARKER not in rendered and "test_svc" not in rendered
            assert 'spamshield_requests_total{route="other",status="404"} 5.0' in rendered
            assert 'spamshield_requests_total{route="/batch",status="413"} 1.0' in rendered
            assert (
                'spamshield_model_load_seconds_count{device="cpu",outcome="success",task="sms"} 1.0'
                in rendered
            )
            assert (
                'spamshield_model_load_seconds_count{device="cpu",outcome="failure",task="sms"} 5.0'
                in rendered
            )
            assert (
                'spamshield_observations_total{bin="0",feature="length",task="sms"} 2.0' in rendered
            )

    asyncio.run(run())
