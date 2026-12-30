"""Compute leakage groups independently of downstream text features."""

import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .partitions import PARTS, Example, Part
from .records import Task, fingerprint

CONTACT = re.compile(r"(?:https?://|www\.)\S+|(?<!\S)\S+@\S+")
NUMBER = re.compile(r"\+?\d(?:[\s().-]*\d)*")
Official = Literal["train", "dev", "test", "external"]


@dataclass(frozen=True)
class Item:
    uid: str
    task: Task
    language: Literal["en", "es", "de"]
    text: str
    label: Literal[0, 1]
    external: bool = False
    official: Official | None = None
    subject: str = ""
    links: tuple[str, ...] = ()
    translation: str | None = None


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def template(text: str) -> str:
    masked = CONTACT.sub(" <contact> ", normalize(text))
    return " ".join(NUMBER.sub(" <number> ", masked).split())


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def keys(row: Item) -> Iterator[str]:
    yield "text:" + _digest(template(row.text))
    if row.translation:
        yield "family:" + row.translation
    if row.task == "email":
        for link in row.links:
            yield "thread:" + link
        subject = template(row.subject)
        if len(subject) >= 12 and len(subject.split()) >= 3:
            yield "subject:" + _digest(subject)
        if row.subject and row.text.startswith(row.subject + "\n"):
            body = template(row.text[len(row.subject) + 1 :])
            if len(body) >= 40:
                yield "text:" + _digest(body)


def components(items: list[Item]) -> dict[str, list[Item]]:
    """Union transitive links, including threads whose parent is absent."""
    parent = {r.uid: r.uid for r in items}
    if len(parent) != len(items):
        raise ValueError("Duplicate record ID")

    def find(uid: str) -> str:
        while uid != parent[uid]:
            parent[uid] = parent[parent[uid]]
            uid = parent[uid]
        return uid

    owners: dict[str, str] = {}
    for row in items:
        for key in keys(row):
            a, b = find(owners.setdefault(key, row.uid)), find(row.uid)
            if a != b:
                parent[max(a, b)] = min(a, b)
    groups: dict[str, list[Item]] = defaultdict(list)
    for row in items:
        groups[find(row.uid)].append(row)
    return {fingerprint(sorted(r.uid for r in rows)): rows for rows in groups.values()}


def _stratum(r: Example) -> str:
    return f"{r.language}_{r.label}"


def grouped_folds(rows: list[Example], seed: int, n: int = 5) -> list[list[int]]:
    groups = [row.group for row in rows]
    labels = [_stratum(r) for r in rows]
    splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    folds = [held.tolist() for _, held in splitter.split(np.zeros(len(rows)), labels, groups)]
    for fold in folds:
        if {labels[i] for i in fold} != set(labels):
            raise ValueError("A fold is missing a language or class")
    return folds


def _check(parts: dict[Part, list[Example]]) -> None:
    ids: set[str] = set()
    seen: set[str] = set()
    for part in PARTS:
        rows = parts[part]
        groups = {r.group for r in rows}
        if seen & groups:
            raise ValueError("Group crosses partition boundary")
        seen.update(groups)
        if not rows or any(
            {r.label for r in rows if r.language == lang} != {0, 1}
            for lang in {r.language for r in rows}
        ):
            raise ValueError("Missing partition or class")
        for r in rows:
            if r.uid in ids:
                raise ValueError("Repeated record across partitions")
            ids.add(r.uid)
    if len({frozenset(r.language for r in parts[p]) for p in PARTS[:3]}) != 1:
        raise ValueError("Primary language missing from a partition")


@dataclass(frozen=True)
class Allocation:
    parts: dict[Part, list[Example]]
    audit: dict[str, int]


def allocate(task: Task, groups: dict[str, list[Item]], seed: int) -> Allocation:
    parts: dict[Part, list[Example]] = {p: [] for p in PARTS}
    pool: list[Example] = []
    counts: Counter[str] = Counter()
    all_rows = [r for rows in groups.values() for r in rows if r.task == task]
    counts["total"] = len(all_rows)
    counts["external_input"] = sum(r.external for r in all_rows)
    counts["exact_duplicates"] = len(all_rows) - len({r.text for r in all_rows})
    by_text: dict[str, set[int]] = defaultdict(set)
    for r in all_rows:
        by_text[_digest(normalize(r.text))].add(r.label)
    counts["conflicting_texts"] = sum(len(v) > 1 for v in by_text.values())
    limit = max(50, len(all_rows) // 100)
    counts["broad_limit"] = limit
    for group, rows in sorted(groups.items()):
        selected = [r for r in rows if r.task == task]
        if not selected:
            continue
        counts["groups"] += 1
        counts["largest_group"] = max(counts["largest_group"], len(selected))
        counts["mixed_label_groups"] += int(len({row.label for row in selected}) > 1)
        counts["mixed_language_groups"] += int(len({row.language for row in selected}) > 1)
        counts["broad_groups"] += int(len(selected) > limit)
        if len(selected) != len(rows):
            counts["cross_task_removed"] += len(selected)
            continue
        if len(selected) > limit:
            counts["broad_removed"] += len(selected)
            continue
        primary = [r for r in selected if not r.external]
        if primary:
            counts["external_overlap_removed"] += len(selected) - len(primary)
            selected = primary
        official = {r.official for r in selected if r.official is not None}
        if len(official) > 1:
            counts["official_overlap_removed"] += len(selected)
            continue
        destination: Part | None = "external" if not primary else next(iter(official), None)
        if primary and destination == "external":
            raise ValueError("Primary records cannot be external")
        for r in selected:
            item = Example(uid=r.uid, group=group, text=r.text, label=r.label, language=r.language)
            (pool if destination is None else parts[destination]).append(item)
    if pool:
        pool.sort(key=lambda r: r.uid)
        for i, indices in enumerate(grouped_folds(pool, seed)):
            dest: Part = "test" if i == 0 else "dev" if i == 1 else "train"
            parts[dest].extend(pool[j] for j in indices)
    _check(parts)
    counts["removed"] = counts["total"] - sum(len(rows) for rows in parts.values())
    counts["group_overlap"] = sum(len({r.group for r in block}) for block in parts.values()) - len(
        {r.group for block in parts.values() for r in block}
    )
    for part, block in parts.items():
        block.sort(key=lambda r: r.uid)
        counts[part] = len(block)
        counts[f"{part}_groups"] = len({r.group for r in block})
        lengths = sorted(len(r.text) for r in block)
        for q in (50, 95, 100):
            counts[f"{part}_length_p{q}"] = lengths[(len(lengths) - 1) * q // 100]
        counts.update(f"{part}_{_stratum(r)}" for r in block)
    return Allocation(parts, dict(counts))
