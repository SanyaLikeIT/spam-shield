import json
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from spamshield import partitions
from spamshield.grouping import Item, allocate, components, grouped_folds, template
from spamshield.partitions import PARTS, Part, Pins, load_partition, serialize
from spamshield.records import Mode, fingerprint, save
from spamshield.splits import describe


def sample(index: int, **kwargs: str) -> Item:
    word = chr(97 + index // 26) + chr(97 + index % 26)
    return Item(
        uid=fingerprint(index),
        task="sms",
        language="en",
        text=kwargs.get("text", f"neutral token{word}"),
        label=1 if index % 2 else 0,
        external=index >= 80,
    )


def examples() -> list[Item]:
    return [sample(i) for i in range(84)]


def test_template_keys_do_not_modify_examples() -> None:
    raw = "Ｐｌａｎ　24\t A@example.org https://example.org/a"
    assert template(raw) == template("plan １２３ b@example.org www.example.org")
    assert template("item +1 (212) 555-0101") == template("ITEM 123456")
    assert sample(1, text=raw).text == raw


def test_union_across_threads_templates_and_translation_families() -> None:
    a = replace(sample(1), task="email", links=("1",))
    b = replace(sample(2), task="email", links=("1", "2"))
    c = replace(sample(3), task="email", links=("2",), subject="A fairly long subject")
    d = replace(sample(4), task="email", subject="A FAIRLY LONG SUBJECT", translation="pair")
    e = replace(sample(5), language="de", translation="pair")
    assert len(components([a, b, c, d, e])) == 1
    assert len(components([a, c])) == 2
    with pytest.raises(ValueError, match="Duplicate"):
        components([a, a])


def test_reproducibility_and_folds() -> None:
    rows = examples()
    result = allocate("sms", components(rows), 42)
    again = allocate("sms", components(rows[::-1]), 42)
    assert result == again and result.audit["group_overlap"] == 0
    assert {k: len(v) for k, v in result.parts.items()} == {
        "train": 48,
        "dev": 16,
        "test": 16,
        "external": 4,
    }
    assert describe("sms", 42, {}, result).key == describe("sms", 42, {}, again).key
    assert allocate("sms", components(rows), 123).parts != result.parts
    ids = [{r.uid for r in result.parts[part]} for part in PARTS]
    assert len(set.union(*ids)) == sum(map(len, ids)) == 84
    train = result.parts["train"]
    folds = grouped_folds(train, 42)
    assert sorted(i for fold in folds for i in fold) == list(range(len(train)))
    for fold in folds:
        assert {train[i].label for i in fold} == {0, 1}


def test_mixed_groups_overlap_and_known_splits() -> None:
    rows = examples()
    rows[3] = replace(rows[3], text=rows[0].text)
    rows[4] = replace(rows[4], official="test")
    rows[5] = replace(rows[5], official="train")
    rows[6] = replace(rows[6], official="dev")
    rows[80] = replace(rows[80], text=rows[0].text)
    rows.extend(
        [replace(sample(110 + i, text="shared template"), external=False) for i in range(51)]
    )
    rows.append(replace(sample(201), text=rows[1].text, task="email"))
    plan = allocate("sms", components(rows), 42)
    membership = {r.uid: p for p, block in plan.parts.items() for r in block}
    assert membership[rows[0].uid] == membership[rows[3].uid]
    assert rows[80].uid not in membership
    for i in (4, 5, 6):
        assert membership[rows[i].uid] == rows[i].official
    assert plan.audit["external_overlap_removed"] == 1
    assert plan.audit["conflicting_texts"] == 2
    assert plan.audit["broad_removed"] == 51
    assert plan.audit["cross_task_removed"] == 1
    assert plan.audit["removed"] == 53
    rows[4] = replace(rows[4], text=rows[5].text)
    assert allocate("sms", components(rows), 42).audit["official_overlap_removed"] == 2


def test_holdout_access_denied_before_any_file_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(partitions, "LOCK", tmp_path / "absent.json")
    modes: tuple[Mode, ...] = ("fixture", "pilot", "development", "simulation", "research", "final")
    environments: tuple[Literal["local", "kaggle"], ...] = ("local", "kaggle")
    sealed: tuple[Part, ...] = ("test", "external")
    for mode in modes:
        for environment in environments:
            for part in sealed:
                with pytest.raises(PermissionError):
                    load_partition("sms", part, mode, environment=environment)
    with pytest.raises(PermissionError):
        load_partition("sms", "train", "final")


def test_only_train_vocabulary_and_snapshot_integrity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = allocate("sms", components(examples()), 42)
    spec = describe("sms", 42, {}, plan)
    folder = tmp_path / "partitions" / spec.key
    folder.mkdir(parents=True)
    save(folder / "manifest.json", spec)
    for p in PARTS[:2]:
        (folder / f"{p}.jsonl").write_bytes(serialize(plan.parts[p]))
    pins = tmp_path / "pins.json"
    save(pins, Pins(sms=spec.key, email="0" * 64, toxicity="1" * 64))
    monkeypatch.setattr(partitions, "LOCK", pins)
    monkeypatch.setenv("SPAMSHIELD_STORE", str(tmp_path))
    train = load_partition("sms", "train", "research")
    assert train == load_partition("sms", "train", "pilot", environment="kaggle")
    dev = load_partition("sms", "dev", "development")
    vectorizer = TfidfVectorizer()
    vectorizer.fit([r.text for r in train])
    held_words = {r.text.split()[-1] for r in dev + plan.parts["test"] + plan.parts["external"]}
    assert held_words.isdisjoint(vectorizer.vocabulary_)
    assert "neutral" in vectorizer.vocabulary_
    (folder / "train.jsonl").write_bytes(serialize(dev))
    with pytest.raises(ValueError, match="checksum"):
        load_partition("sms", "train", "development")
    data = json.loads((folder / "manifest.json").read_bytes())
    data["files"]["train"] = data["files"]["dev"]
    (folder / "manifest.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="manifest"):
        load_partition("sms", "train", "development")
