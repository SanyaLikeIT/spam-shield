from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import DistilBertConfig, DistilBertForSequenceClassification

from spamshield.linear import Options, export, fit_views
from spamshield.onnx_graphs import neural_graph, quantize, sparse_graph
from spamshield.partitions import Example
from spamshield.portable import check_profile, session, sparse_inputs
from spamshield.records import fingerprint


def test_sparse_real_runtime_and_profile(tmp_path: Path) -> None:
    data = [
        Example(
            uid=fingerprint(i),
            group=fingerprint(i),
            text="tea time" if i % 2 else "park walk",
            label=1 if i % 2 else 0,
            language="en",
        )
        for i in range(20)
    ]
    fit = next(fit_views(data[:16], data[16:], Options(), 42, ("union",), ("svc",)))
    bundle = export(fit, "sms", "0" * 64, 42, Options())
    path = tmp_path / "linear.onnx"
    sparse_graph(bundle, path)
    runtime = session(path, "linear", "cpu", 0, 2, tmp_path / "events")
    for texts in [["tea time"], ["park walk", "☃", "tea"], ["☃"]]:
        inputs = sparse_inputs(bundle.transformer(), texts)
        actual = runtime.run(None, inputs)[0]
        np.testing.assert_allclose(actual[:, 1] - actual[:, 0], bundle.score(texts), atol=1e-10)
    profile = Path(runtime.end_profiling())
    assert "CPUExecutionProvider" in check_profile(profile, "cpu", True)
    with pytest.raises(RuntimeError, match="placement"):
        check_profile(profile, "cuda", True)
    with pytest.raises(ValueError, match="precision"):
        session(path, "fp16", "cpu", 0, 2)
    with pytest.raises(ValueError, match="axes"):
        session(path, "fp32", "cpu", 0, 2)


def test_tiny_dynamic_distilbert_and_int8(tmp_path: Path) -> None:
    torch.manual_seed(42)
    model = DistilBertForSequenceClassification(
        DistilBertConfig(  # type: ignore[no-untyped-call]
            vocab_size=12, n_layers=1, dim=16, n_heads=2, hidden_dim=32, max_position_embeddings=32
        )
    ).eval()
    fp = tmp_path / "fp32.onnx"
    quant = tmp_path / "int8.onnx"
    neural_graph(model, fp, torch.device("cpu"))
    quantize(fp, quant)
    original = session(fp, "fp32", "cpu", 0, 2, tmp_path / "fp32")
    compressed = session(quant, "int8", "cpu", 0, 2, tmp_path / "int8")
    for batch, length in [(1, 3), (3, 7), (2, 32)]:
        ids = torch.randint(1, 12, (batch, length))
        mask = torch.ones_like(ids)
        mask[-1, -1] = 0
        with torch.no_grad():
            expected = model(input_ids=ids, attention_mask=mask).logits.numpy()
        feeds = {"input_ids": ids.numpy(), "attention_mask": mask.numpy()}
        np.testing.assert_allclose(original.run(None, feeds)[0], expected, atol=1e-5)
        np.testing.assert_allclose(compressed.run(None, feeds)[0], expected, atol=0.005)
    for runtime in [original, compressed]:
        assert check_profile(Path(runtime.end_profiling()), "cpu", False)


def test_threshold_drift_can_fail_even_when_logits_are_close() -> None:
    from spamshield.calibration import Calibration, Policy
    from spamshield.parity import compare, tolerances
    from spamshield.portable import SPARSE, Manifest

    meta = Manifest(
        task="sms",
        source="selected",
        trained="0" * 64,
        split="1" * 64,
        labels=["ham", "spam"],
        calibration=Calibration(kind="margin", method="platt", slope=1.0, intercept=0.0),
        policies={"en": Policy(task="sms", low=0.5, high=0.5)},
        limit=4096,
        inputs=SPARSE,
        versions={},
        assets={"linear.onnx": "2" * 64, "vectorizer.json": "3" * 64},
    )
    dev = [
        Example(
            uid=fingerprint(i),
            group=fingerprint(i),
            text="demo",
            language="en",
            label=1 if i else 0,
        )
        for i in range(2)
    ]
    baseline = np.array([[0.0, -1.0], [0.0, 0.0]])
    limits = tolerances()["linear"]
    result = compare(dev, meta, baseline, baseline, limits, baseline, baseline, baseline)
    assert result["status"] == "within_limits"
    drift = baseline.copy()
    drift[1, 1] = -1e-8
    failed = compare(dev, meta, baseline, drift, limits, baseline, baseline, baseline)
    assert failed["thresholds"]["en.low"]["changes"] == 1
    assert failed["outside_band"] == 0 and failed["status"] == "research_only"
    assert set(failed["failed"]) == {"decision_rate", "recall_loss"}
    with pytest.raises(ValueError, match="alignment"):
        compare(dev, meta, baseline, drift[:1], limits, baseline, baseline, baseline)
    with pytest.raises(ValueError, match="finite"):
        compare(dev, meta, baseline, drift + np.nan, limits, baseline, baseline, baseline)
    with pytest.raises(ValueError, match="metadata"):
        Manifest.model_validate({**meta.model_dump(), "labels": ["spam", "ham"]})
