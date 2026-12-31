from pathlib import Path

import pytest

from spamshield.calibration import Calibration, Policy
from spamshield.linear import Options, export, fit_views
from spamshield.partitions import Example, split_key
from spamshield.records import Artifact, Run, fingerprint, save, sha
from spamshield.registry import Catalog, Model


@pytest.fixture
def local_models(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    store = tmp_path / "store"
    monkeypatch.setenv("SPAMSHIELD_STORE", str(store))
    rows = [
        Example(
            uid=fingerprint(i),
            group=fingerprint(i),
            label=1 if i % 2 else 0,
            text="orange blossom" if i % 2 else "blue kite",
            language="en",
        )
        for i in range(24)
    ]
    config = Options()
    fitted = fit_views(rows[:20], rows[20:], config, 42, ("char",), ("svc", "nb"))
    path = store / "inference" / "sms"
    prepared = tmp_path / "prepared"
    key = split_key("sms")
    cards = []
    for fit in fitted:
        name = "test_" + fit.method
        bundle = export(fit, "sms", key, 42, config)
        save(prepared / (name + ".json"), bundle)
        file = Artifact.from_file(prepared, name + ".json", "model")
        cards.append(
            Model(
                name=name,
                task="sms",
                family="linear",
                source=fingerprint("fixture"),
                split=key,
                devices=["cpu"],
                research_only=[],
                method=fit.method,
                calibration=Calibration(
                    kind="margin" if fit.method == "svc" else "logit",
                    method="platt",
                    slope=1.0,
                    intercept=0.0,
                ),
                policies={"en": Policy(task="sms", low=0.4, high=0.7)},
                files=[file],
                limit=4096,
                parameters=fit.width + 1,
                weights=file.name,
            )
        )
    save(prepared / "catalog.json", Catalog(task="sms", models=cards))
    run = Run(
        task="sms",
        stage="registry",
        mode="fixture",
        seed=42,
        source_code=fingerprint("fixture"),
        software={},
        configuration={},
        inputs={"catalog": sha(prepared / "catalog.json")},
        split=key,
        model_revisions={},
    )
    save(path / "run.json", run)
    prepared.rename(path / run.key)
    return path / run.key
