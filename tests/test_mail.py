import hashlib
import io
import json
import tarfile
from email.message import EmailMessage
from pathlib import Path

import pytest

from spamshield.mail import MANIFEST, Catalogue, Collection, Part, messages, prepare
from spamshield.mailtext import MAX_MESSAGE, parse_mail
from spamshield.records import fingerprint, sha


def test_prefer_plain_over_html_and_ignore_attachments() -> None:
    message = EmailMessage()
    message["Subject"] = "Re: Résumé"
    message["From"] = "sender@example.org"
    message["X-Spam-Status"] = "Yes"
    message["X-Folder"] = "easy_ham"
    message.set_content("Quiet morning at the station.", charset="iso-8859-1", cte="base64")
    message.add_alternative("<p>other version</p>", subtype="html")
    message.add_attachment("never include this", filename="report.txt")
    parsed = parse_mail(message.as_bytes())
    assert parsed.text == "Résumé\nQuiet morning at the station."
    assert not parsed.damaged


def test_passive_html_and_encoded_subject() -> None:
    data = (
        b"Subject: =?iso-8859-1?q?caf=E9?=\r\n"
        b"Content-Type: text/html; charset=iso-8859-1\r\n"
        b"Content-Transfer-Encoding: quoted-printable\r\n\r\n"
        b"<head><title>hidden</title><style>hidden</style></head>"
        b"<p>caf=E9 &amp; tea</p><script>hidden</script><img src=3D'https://example.org'>"
        b"<a href=3D'https://example.org'>visible</a><blockquote>quote</blockquote>"
    )
    assert parse_mail(data).text == "café\ncafé & tea\nvisible"


def test_repeated_history_and_contacts() -> None:
    raw = (
        b"Subject: Re: Fwd: [SPAM] itinerary\n\n"
        b"From: fixture\nX-Spam-Status: Yes\n"
        b"First line contact@example.org https://example.org/hidden\n"
        b"> repeated material\n>> repeated material\n"
        b"Second line C:\\mail\\spam /home/fixture/folder\n"
        b"Enron SpamAssassin hard_ham\n"
        b"-----Original Message-----\nrepeated material\n"
    )
    assert parse_mail(raw).text == "itinerary\nFirst line\nSecond line"


def test_link_thread_without_features() -> None:
    parent = parse_mail(b"Message-ID: <xyz@example.org>\n\nfirst")
    reply = parse_mail(b"In-Reply-To: <xyz@example.org>\nReferences: <xyz@example.org>\n\nsecond")
    assert parent.thread_links == reply.thread_links
    assert len(parent.thread_links) == 1 and len(parent.thread_links[0]) == 64
    assert parent.text == "first" and reply.text == "second"


def test_absent_body_or_broken_mime() -> None:
    assert parse_mail(b"Subject: subject only\n\n").text == "subject only"
    assert not parse_mail(b"").text
    assert not parse_mail(b"Content-Type: message/rfc822\n\nSubject: nested\n\ninner").text
    malformed = b"Subject: title\nContent-Type: multipart/mixed; boundary=broken\n\nbad"
    parsed = parse_mail(malformed)
    assert parsed.damaged and parsed.text == "title"
    assert parse_mail(b"Content-Type: text/plain; charset=invalid\n\ncaf\xe9").body == "café"
    with pytest.raises(ValueError, match="size"):
        parse_mail(b"X" * (MAX_MESSAGE + 1))


def test_isolated_attachments_and_quoted_html() -> None:
    assert not parse_mail(b"Content-Disposition: attachment\n\nhidden").text
    assert not parse_mail(b'Content-Type: text/plain; name="notes.txt"\n\nhidden').text
    assert parse_mail(b"\nvisible\nOn Monday, someone wrote:\nhidden").text == "visible"
    assert (
        parse_mail(b"\nvisible\n----------------- Forwarded by someone\nhidden").text == "visible"
    )


def _archive(tmp_path: Path, source: Part, bodies: list[bytes], *, link: bool = False) -> Part:
    path = tmp_path / source.filename
    apache = source.filename.endswith(".bz2")
    with tarfile.open(path, "w:bz2" if apache else "w:gz") as tar:
        if apache:
            tar.addfile(tarfile.TarInfo("folder/cmds"))
        for pos, body in enumerate(bodies):
            info = tarfile.TarInfo(f"folder/{pos:04d}." + "0" * 32)
            info.size = len(body)
            if link:
                info.type = tarfile.SYMTYPE
                info.linkname = "outside"
            tar.addfile(info, io.BytesIO(body))
    return source.model_copy(
        update={"bytes": path.stat().st_size, "rows": len(bodies), "sha256": sha(path)}
    )


def _group(source: Collection, parts: list[Part]) -> Collection:
    fields = [part.model_dump(exclude={"schema_version"}) for part in parts]
    return Collection.model_validate(
        {
            **source.model_dump(),
            "archives": fields,
            "rows": sum(p.rows for p in parts),
            "sha256": fingerprint(fields),
        }
    )


def test_raw_pipeline_quarantines_shared_source_and_cross_corpus_matches(tmp_path: Path) -> None:
    sources = Catalogue.model_validate_json(MANIFEST.read_bytes())
    enron, apache = sources.enron.archives, sources.apache.archives
    shared = b"\ncommon mail"
    same = b"\nprimary overlap"
    cat = Catalogue(
        enron=_group(
            sources.enron,
            [
                _archive(tmp_path, enron[0], [same, b""]),
                _archive(tmp_path, enron[-2], [b"\nbusiness"]),
                _archive(tmp_path, enron[-1], [shared]),
            ],
        ),
        apache=_group(
            sources.apache,
            [
                _archive(tmp_path, apache[0], [same, b"\ntravel"]),
                _archive(tmp_path, apache[-1], [shared]),
            ],
        ),
    )
    audit = prepare(cat, tmp_path, lambda text: True)
    assert audit["enron_quarantined"] == audit["apache_matches_quarantined"] == 1
    assert audit["apache_matches_primary"] == audit["enron_empty"] == 1
    for name, expected in [
        ("enron", ["primary overlap", "business"]),
        ("apache", ["travel", "common mail"]),
    ]:
        rows = [json.loads(line) for line in (tmp_path / f"{name}.jsonl").read_text().splitlines()]
        assert [row["text"] for row in rows] == expected
        assert [row["label"] for row in rows] == [0, 1]


def test_refuse_untrusted_entries_and_incorrect_labels(tmp_path: Path) -> None:
    sources = Catalogue.model_validate_json(MANIFEST.read_bytes())
    sh = sources.enron.archives[-1]
    with pytest.raises(ValueError, match="isolated"):
        _group(sources.enron, [sh.model_copy(update={"quarantine": False})])
    with pytest.raises(ValueError, match="label"):
        _group(sources.apache, [sources.apache.archives[-1].model_copy(update={"label": "ham"})])
    link = _archive(tmp_path, sh, [b""], link=True)
    path = tmp_path / link.filename
    with pytest.raises(ValueError, match="Unsupported"):
        list(messages(path, link))
    assert not (tmp_path / "outside").exists()
    with pytest.raises(ValueError, match="checksum"):
        list(messages(path, link.model_copy(update={"sha256": hashlib.sha256(b"").hexdigest()})))


def test_nested_markup_and_residual_metadata() -> None:
    raw = (
        b"Subject: route\nContent-Type: text/html\n\n"
        b"<div>&lt;img src='no'&gt;Visible</div><div>notice</div>"
        b"<div>Enron X-Spam-Status: hidden</div><div>path=/maildir/ham/item</div>"
        b"<div>Enron &gt; repeated</div><div>" + b"Y" * 76 + b"</div>"
    )
    assert parse_mail(raw).text == "route\nVisible\nnotice"


def test_mixed_mime_skips_nested_attachment() -> None:
    outer = EmailMessage()
    outer.make_mixed()
    nested = EmailMessage()
    nested.set_content("discard this alternative")
    nested.add_alternative("<b>another version</b>", subtype="html")
    nested["Content-Disposition"] = "attachment"
    outer.attach(nested)
    body = EmailMessage()
    body.set_content("Testing a neutral subject.", cte="quoted-printable")
    outer.attach(body)
    assert parse_mail(outer.as_bytes()).text == "Testing a neutral subject."


def test_invalid_release_inventory_and_archive_count(tmp_path: Path) -> None:
    sources = Catalogue.model_validate_json(MANIFEST.read_bytes())
    wrong = sources.enron.model_dump()
    wrong["rows"] += 1
    with pytest.raises(ValueError, match="inventory"):
        Collection.model_validate(wrong)
    archive = _archive(tmp_path, sources.apache.archives[0], [b"one"])
    with pytest.raises(ValueError, match="Missing"):
        list(messages(tmp_path / archive.filename, archive.model_copy(update={"rows": 2})))


def test_unmarked_encoded_blocks_and_dividers() -> None:
    raw = b"\nvisible\n" + (b"QUJD" * 15 + b"\n") * 3 + b"_" * 76 + b"\nend"
    assert parse_mail(raw).text == "visible\nend"
