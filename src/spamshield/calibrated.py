"""Resolve a sparse model and its matching calibration from verified local runs."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .calibration import Calibration, Policy, Values
from .classic import objective
from .linear import Bundle, load_bundle
from .partitions import split_key
from .records import Receipt, Run, Task, fingerprint
from .transformer import languages
from .vault import restore, storage


def research_files(
    task: Task, stage: str, seed: int, work: Path, *, neural: bool = False
) -> tuple[Run, Receipt, Path]:
    base = storage()
    directory = base / stage / task
    if neural:
        directory /= "research"
    run = Run.model_validate_json((directory / "run.json").read_bytes())
    if (
        run.stage != ("optuna" if stage == "search" else stage)
        or run.task != task
        or run.mode != "research"
        or run.split != split_key(task)
        or run.seed != seed
    ):
        raise ValueError("Unexpected research run")
    receipt = Receipt.model_validate_json((base / "index" / run.key / "receipt.json").read_bytes())
    return run, receipt, restore(base, run, receipt, work)


@dataclass
class Calibrated:
    bundle: Bundle
    calibration: Calibration
    policies: dict[str, Policy]
    inputs: dict[str, str]

    def probability(self, texts: list[str]) -> Values:
        return self.calibration.predict(self.bundle.score(texts))

    @classmethod
    def load(cls, task: Task, seed: int, name: str, work: Path) -> tuple["Calibrated", str, Values]:
        section = "search" if name == "selected" else "classical"
        source, receipt, folder = research_files(task, section, seed, work / section)
        run, meta, payload = research_files(task, "calibration", seed, work / "calibration")
        models = [a for a in receipt.artifacts if a.kind == "model" and Path(a.name).stem == name]
        if (
            run.inputs[section] != source.key
            or source.configuration.get("objective", "ap") != objective(task)
            or run.inputs[section + "_receipt"] != fingerprint(receipt.model_dump())
            or len(models) != 1
        ):
            raise ValueError("Mismatched model source")
        item = models[0]
        bundle = load_bundle(folder / item.name, item.sha256, task, split_key(task))
        spec = json.loads((payload / "policies.json").read_bytes())[name]
        info = spec["calibration"]
        mapping = Calibration.model_validate(info["methods"][info["selected"]]["fit"])
        policies = {k: Policy.model_validate(v["policy"]) for k, v in spec["languages"].items()}
        dev = json.loads((payload / "dev.json").read_bytes())
        scores = np.asarray(dev["margins"][name], dtype=np.float64)
        if (
            spec["digest"] != item.sha256
            or bundle.seed != seed
            or mapping.kind != ("margin" if bundle.method == "svc" else "logit")
            or set(policies) != set(languages(task))
            or any(p.task != task for p in policies.values())
            or dev["order"] != run.inputs["dev_order"]
            or scores.ndim != 1
            or not np.isfinite(scores).all()
        ):
            raise ValueError("Incompatible classifier calibration")
        inputs = {
            section: source.key,
            "model": item.sha256,
            "calibration": run.key,
            "calibration_receipt": fingerprint(meta.model_dump()),
        }
        return cls(bundle, mapping, policies, inputs), dev["order"], scores
