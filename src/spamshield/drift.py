"""Non-overlapping windows of aggregate counts. No message or identifier is buffered."""

import json
import math
from bisect import bisect_left
from dataclasses import dataclass
from typing import Self

from pydantic import Field, model_validator

from .partitions import TASKS, load_partition, split_key
from .records import Digest, Record, Task, atomic, canonical, fingerprint, sha
from .settings import Device
from .vault import PROJECT

PATH = PROJECT / "configs/reference.json"
LENGTH = (80, 160, 320)
DIGITS = (0, 3, 8)
LANGUAGES = ("en", "es", "de")
WINDOW = 256
MINIMUM = WINDOW
PSI_LIMIT = 0.25
JS_LIMIT = 0.08
BINS = {"length": 4, "digits": 4, "language": 3, "score": 10}


def features(text: str, language: str) -> dict[str, int]:
    return {
        "length": bisect_left(LENGTH, len(text)),
        "digits": bisect_left(DIGITS, sum(c.isdigit() for c in text)),
        "language": LANGUAGES.index(language),
    }


def histogram() -> dict[str, list[int]]:
    return {name: [0] * size for name, size in BINS.items()}


def increment(counts: dict[str, list[int]], indices: dict[str, int]) -> None:
    for name, i in indices.items():
        counts[name][i] += 1


class Profile(Record):
    task: Task
    device: Device
    model: str = Field(pattern="^[a-z0-9_]{1,80}$")
    version: Digest
    split: Digest
    baseline: dict[str, list[int]]

    @model_validator(mode="after")
    def check(self) -> Self:
        if set(self.baseline) != set(BINS) or len({sum(b) for b in self.baseline.values()}) != 1:
            raise ValueError("Reference population mismatch")
        for key, bins in self.baseline.items():
            if len(bins) != BINS[key] or min(bins) < 0 or sum(bins) < WINDOW:
                raise ValueError("Invalid reference histogram")
        return self


class Reference(Record):
    development: Digest
    profiles: list[Profile]

    @property
    def version(self) -> str:
        return fingerprint(self.model_dump())

    @classmethod
    def load(cls) -> Self:
        data = json.loads(PATH.read_bytes())
        ref = cls.model_validate(data["reference"])
        if ref.version != data["version"] or len(
            {(p.task, p.model, p.device) for p in ref.profiles}
        ) != len(ref.profiles):
            raise ValueError("Invalid reference digest or duplicate model")
        return ref


def build() -> Reference:
    file = PROJECT / "frontend/public/development.json"
    digest = sha(file)
    if digest != (PROJECT / "frontend/src/development.sha256").read_text().strip():
        raise ValueError("Development snapshot changed")
    reports = json.loads(file.read_bytes())
    profiles = []
    for task, report in zip(TASKS, reports, strict=True):
        if (
            report["task"] != task
            or report["partition"] != "dev"
            or report["split"] != split_key(task)
        ):
            raise ValueError("Invalid reference split")
        rows = load_partition(task, "dev", "development")
        counts = histogram()
        for row in rows:
            increment(counts, features(row.text, row.language))
        keys = sorted({(s["model"], s["device"], s["version"]) for s in report["slices"]})
        for name, device, version in keys:
            selected = [
                s
                for s in report["slices"]
                if (s["model"], s["device"], s["version"]) == (name, device, version)
            ]
            if sorted(s["language"] for s in selected) != sorted({r.language for r in rows}):
                raise ValueError("Missing or repeated language slice")
            score = [sum(s["bins"][i]["n"] for s in selected) for i in range(BINS["score"])]
            profiles.append(
                Profile(
                    task=task,
                    model=name,
                    device=device,
                    version=version,
                    split=report["split"],
                    baseline={**counts, "score": score},
                )
            )
    return Reference(development=digest, profiles=profiles)


@dataclass(frozen=True)
class Drift:
    psi: float
    js: float

    @property
    def high(self) -> bool:
        return self.psi >= PSI_LIMIT and self.js >= JS_LIMIT


def compare(reference: list[int], observed: list[int]) -> Drift | None:
    if len(reference) != len(observed) or len(reference) < 2 or min(*reference, *observed) < 0:
        raise ValueError("Incompatible histograms")
    if min(sum(reference), sum(observed)) < MINIMUM:
        return None

    def smooth(values: list[int]) -> list[float]:
        n = sum(values) + len(values) * 0.5
        return [(v + 0.5) / n for v in values]

    psi = js = 0.0
    for p, q in zip(smooth(reference), smooth(observed), strict=True):
        mid = (p + q) / 2
        psi += (p - q) * math.log(p / q)
        js += (p * math.log2(p / mid) + q * math.log2(q / mid)) / 2
    return Drift(psi, js)


class Window:
    def __init__(self, profile: Profile):
        self.profile = profile
        self.n = 0
        self.counts = histogram()
        self.streak = dict.fromkeys(BINS, 0)

    def push(self, indices: dict[str, int]) -> dict[str, Drift] | None:
        increment(self.counts, indices)
        self.n += 1
        if self.n < WINDOW:
            return None
        result = {}
        for name, ref in self.profile.baseline.items():
            value = compare(ref, self.counts[name])
            if value is None:
                raise ValueError("Insufficient completed window")
            self.streak[name] = min(2, self.streak[name] + 1) if value.high else 0
            result[name] = value
        self.n = 0
        self.counts = histogram()
        return result


if __name__ == "__main__":
    ref = build()
    atomic(PATH, canonical({"version": ref.version, "reference": ref.model_dump()}) + b"\n")
    print(ref.version, len(ref.profiles), "profiles")
