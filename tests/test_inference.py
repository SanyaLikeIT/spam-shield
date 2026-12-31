import json
import subprocess
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest

from spamshield.benchmark import inputs, summarize
from spamshield.inference import Choice, Message, Request, Runtime, Unavailable, models
from spamshield.records import canonical
from spamshield.registry import current
from spamshield.settings import Execution

CPU = Execution(42, 2, 0)
CHOICE = Choice(task="sms", model="test_svc", device="cpu")


def test_lazy_switching_and_no_input_in_results(local_models: Path) -> None:
    engine = Runtime(CPU)
    assert engine.loaded is None
    data = models(CPU)
    assert data["unavailable_tasks"] == ["email", "toxicity"]
    assert len(data["models"]) == 2 and engine.loaded is None
    item = Message(text="orange blossom private@example.invalid", language="en")
    pred = engine.predict(CHOICE, [item])[0]
    assert pred == engine.predict(CHOICE, [item] * 19)[-1]
    ref = weakref.ref(engine.get(CHOICE))
    for method in pred.explanations:
        result = engine.get(CHOICE).explain(item, method)
        assert b"private" not in canonical(result)
    assert pred.model == "test_svc" and pred.device == "cpu" and pred.label == "spam"
    assert b"private" not in canonical(pred.model_dump())
    second = engine.predict(CHOICE.model_copy(update={"model": "test_nb"}), [item])[0]
    assert ref() is None and pred.version != second.version
    engine.unload()
    assert engine.loaded is None


def test_missing_corrupt_and_wrong_backend_fail_closed(local_models: Path) -> None:
    engine = Runtime(CPU)
    for change in ({"device": "cuda"}, {"task": "email"}, {"model": "unknown"}):
        with pytest.raises(Unavailable):
            engine.get(CHOICE.model_copy(update=change))
    with pytest.raises(ValueError, match="language"):
        engine.predict(CHOICE, [Message(text="Hallo", language="de")])
    engine.unload()
    weights = local_models / "test_svc.json"
    weights.write_bytes(b"X" + weights.read_bytes()[1:])
    with pytest.raises(Unavailable):
        engine.get(CHOICE)
    assert engine.loaded is None
    (local_models / "catalog.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="checksum"):
        current("sms")


def test_stdin_cli_and_python_parity(local_models: Path) -> None:
    request = Request(**CHOICE.model_dump(), message=Message(text="blue kite", language="en"))
    expected = Runtime(CPU).one(request).model_dump()
    command = [sys.executable, "-m", "spamshield", "predict"]
    completed = subprocess.run(
        command, input=request.model_dump_json(), capture_output=True, text=True, check=True
    )
    assert json.loads(completed.stdout)["prediction"] == expected
    assert "blue kite" not in completed.stdout + completed.stderr
    error = subprocess.run(command, input=b'{"text":"private_demo"}', capture_output=True)
    assert error.returncode != 0 and b"private_demo" not in error.stderr + error.stdout


def test_benchmark_contract() -> None:
    assert inputs("sms") == inputs("sms") and len(inputs("email")) == 8
    assert {m.language for m in inputs("toxicity")} == {"en", "es", "de"}
    result = summarize([0.001, 0.002, 0.003], 8)
    assert result == pytest.approx({"p50_ms": 2, "p95_ms": 2.9, "rows_per_second": 4000})
    for invalid in [[], [0.0], [np.nan]]:
        with pytest.raises(ValueError):
            summarize(invalid, 1)
    for value in ["  ", "a" * 16385, "\0"]:
        with pytest.raises(ValueError):
            Message(language="en", text=value)
