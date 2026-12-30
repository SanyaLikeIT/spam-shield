import hashlib
import io
import zipfile
from pathlib import Path
from typing import ClassVar
from urllib.error import URLError

import pytest

from spamshield import acquire
from spamshield.ingestion import english_filter
from spamshield.records import sha
from spamshield.sms import (
    MANIFEST,
    Catalogue,
    Message,
    parse_india,
    parse_uci,
    read_archive,
    screen,
)


def test_uci_preserves_text_and_separates_only_first_tab() -> None:
    data = "ham\t  café\t東京 🙂 \r\nspam\tLine\u2028break\t".encode()
    assert parse_uci(data) == [
        Message(1, "  café\t東京 🙂 ", 0),
        Message(2, "Line\u2028break\t", 1),
    ]


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"ham\t",
        b"spam\t \t\n",
        b"ham no tab",
        b"ham\t\xff",
        b"other\titem",
        b"spam\tok\n\n",
        b"ham\tA\0B",
        b"\titem",
    ],
)
def test_invalid_uci(data: bytes) -> None:
    with pytest.raises(ValueError) as error:
        parse_uci(data)
    assert "item" not in str(error.value)


def test_csv_preserves_quoting_and_logical_rows() -> None:
    assert parse_india(b'Msg,Label\r\n"test,\n""two""",ham\r\nexample,spam') == [
        Message(1, 'test,\n"two"', 0),
        Message(2, "example", 1),
    ]


@pytest.mark.parametrize(
    "data",
    [
        b"Msg,Label\n",
        b"Msg,Label\n,ham",
        b"Msg,Label\nx,y,ham",
        b"Label,Msg\nspam,x",
        b'Msg,Label\n"x,ham',
        b"Msg,Label\nx,unknown",
        b"Msg,Label\n\xff,ham",
    ],
)
def test_bad_csv(data: bytes) -> None:
    with pytest.raises(ValueError):
        parse_india(data)


def test_archive_validation(tmp_path: Path) -> None:
    source = Catalogue.model_validate_json(MANIFEST.read_bytes()).uci
    data = b"spam\tAlpha\nham\tBeta"
    path = tmp_path / "test.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(source.member, data)
    spec = source.model_copy(
        update={"sha256": sha(path), "member_sha256": hashlib.sha256(data).hexdigest(), "rows": 2}
    )
    assert read_archive(path, spec) == parse_uci(data)
    for change in ({"member": "missing"}, {"member_sha256": "1" * 64}, {"rows": 3}):
        with pytest.raises(ValueError):
            read_archive(path, spec.model_copy(update=change))
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="archive"):
        read_archive(path, spec)


def test_english_selection() -> None:
    english = english_filter()
    assert english("The little green train arrived at the station early this morning.")
    assert not english("El pequeño tren verde ha llegado temprano a la estación esta mañana.")
    assert not english("https://example.org/a/long/path/with/words 123")


def test_screen_removes_overlaps_before_detection() -> None:
    primary = [Message(1, "Full width", 0)]
    external = [
        Message(1, "Full width", 0),
        Message(2, "ＦULL_WidTh!", 1),
        Message(3, "excluded", 0),
        Message(4, "A", 0),
        Message(5, "B", 1),
    ]
    seen = []

    def accept(text: str) -> bool:
        seen.append(text)
        return text != "excluded"

    result, audit = screen(primary, external, accept)
    assert result == external[3:]
    assert seen == ["excluded", "A", "B"]
    assert audit["exact_matches"] == 1
    assert audit["normalized_matches_including_exact"] == 2
    assert audit["excluded_by_language"] == 1
    with pytest.raises(ValueError, match="both classes"):
        screen(primary, external[:-1], accept)


def test_import_is_atomic_and_offline(tmp_path: Path) -> None:
    source = tmp_path / "synthetic"
    target = tmp_path / "private" / "copy"
    source.write_bytes(b"abc")
    expected = sha(source)
    acquire.acquire("unused", target, expected, 3, source)
    source.write_bytes(b"corrupt")
    for limit in (3, 10):
        with pytest.raises(ValueError):
            acquire.acquire("unused", target, expected, limit, source)
    assert target.read_bytes() == b"abc"
    assert list(target.parent.iterdir()) == [target]
    with pytest.raises(ValueError):
        acquire.acquire("http://example.org", target, expected, 3)
    with pytest.raises(ValueError):
        acquire.acquire("unused", target, expected, 3, tmp_path / "missing")


def test_transient_failures_are_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Response(io.BytesIO):
        url: ClassVar[str] = "https://example.org"

    delays: list[int] = []
    calls = 0

    def open_source(url: str, timeout: int) -> Response:
        nonlocal calls
        calls += 1
        if calls < 5:
            raise URLError("unavailable")
        return Response(b"abc")

    monkeypatch.setattr(acquire, "urlopen", open_source)
    monkeypatch.setattr("spamshield.acquire.time.sleep", delays.append)
    target = tmp_path / "item"
    expected = hashlib.sha256(b"abc").hexdigest()
    with pytest.raises(RuntimeError, match="three attempts"):
        acquire.acquire(Response.url, target, expected, 3)
    assert calls == 3 and delays == [1, 2] and not target.exists()
    acquire.acquire(Response.url, target, expected, 3)
    assert sha(target) == expected
