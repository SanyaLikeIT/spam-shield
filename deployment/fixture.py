"""Install a small synthetic CPU classifier only into a fresh CI models volume."""

import tempfile
from pathlib import Path

from spamshield.calibration import Calibration, Policy
from spamshield.linear import Options, export, fit_views
from spamshield.partitions import Example, split_key
from spamshield.records import Artifact, Run, fingerprint, save, sha
from spamshield.registry import Catalog, Model
from spamshield.vault import storage, validate_store


def install() -> None:
    root = storage()
    validate_store(root)
    if root != Path("/models") or any(root.iterdir()):
        raise RuntimeError("Requires a new, empty CI models volume")
    rows = [
        Example(
            uid=fingerprint(i),
            group=fingerprint(i),
            label=1 if i % 2 else 0,
            text="synthetic prize" if i % 2 else "library meeting",
            language="en",
        )
        for i in range(24)
    ]
    options = Options()
    (fitted,) = fit_views(rows[:20], rows[20:], options, 42, ("char",), ("svc",))
    split = split_key("sms")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        save(folder / "selected.json", export(fitted, "sms", split, 42, options))
        file = Artifact.from_file(folder, "selected.json", "model")
        model = Model(
            name="selected",
            task="sms",
            family="linear",
            source=fingerprint("ci"),
            split=split,
            devices=["cpu"],
            research_only=[],
            method="svc",
            limit=4096,
            parameters=fitted.width + 1,
            weights=file.name,
            files=[file],
            calibration=Calibration(kind="margin", method="platt", slope=1.0, intercept=0.0),
            policies={"en": Policy(task="sms", low=0.4, high=0.7)},
        )
        save(folder / "catalog.json", Catalog(task="sms", models=[model]))
        run = Run(
            task="sms",
            stage="registry",
            mode="fixture",
            seed=42,
            source_code=sha(Path(__file__)),
            software={},
            configuration={},
            inputs={"catalog": sha(folder / "catalog.json")},
            split=split,
            model_revisions={},
        )
        target = root / "inference/sms"
        target.mkdir(parents=True)
        folder.rename(target / run.key)
        save(target / "run.json", run)


if __name__ == "__main__":
    install()
