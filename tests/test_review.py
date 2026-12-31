import asyncio
import csv
import uuid
from pathlib import Path

import pytest
from test_api import MARKER, client

from spamshield.inference import Prediction
from spamshield.review import MAX_FILE, MAX_SESSIONS, TTL, Operation, Sessions, parse

URL = "/review/import?model=test_svc&device=cpu&language=en&task=sms"
HEAD = {"Content-Type": "text/csv"}
CSV = f'id,text\r\n=8+8,orange blossom {MARKER}\r\n=8+8,orange blossom {MARKER}\r\n@id,"blue,\nkite"\r\n'


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"\xff",
        b"text\n\xff",
        b"id\ntext",
        b"text,text\n1,2",
        b"text\n",
        b'text\n"oops',
        b"text\n ",
        b"text\nx\x00",
        b"text\nx,y",
        b"text\n" + b"x" * 16385,
        b"text\n" + b"x\n" * 1001,
        b"text\n" + b"x" * MAX_FILE,
    ],
)
def test_reject_csv(data: bytes) -> None:
    with pytest.raises(ValueError):
        parse(data, "en")


def test_csv_boundaries() -> None:
    assert parse(b"\xef\xbb\xbftext,id\nhello,1", "en")[0].text == "hello"
    assert len(parse(b"text\n" + b"x\n" * 1000, "en")) == 1000
    assert len(parse(b"text\n" + b"x" * 16384, "de")[0].text) == 16384
    assert parse(CSV.encode(), "en")[2].text == "blue,\nkite"


def test_priority_and_expiry() -> None:
    p = Prediction(
        task="toxicity",
        model="fixture",
        device="cpu",
        version="0" * 64,
        policy_version="1" * 64,
        language="es",
        score=0.51,
        label="toxic",
        decision="pass",
        explanations=[],
        research_only=False,
    )
    sessions = Sessions()
    key = sessions.create(
        [
            p,
            p.model_copy(update={"decision": "review", "score": 0.76}),
            p.model_copy(update={"decision": "review", "score": 0.61}),
        ]
    )
    review = sessions.get(key)
    a, b, c = review.rows.keys()
    assert review.state().pending == [c, b, a]
    for label in ("ham", "toxic"):
        with pytest.raises(ValueError):
            review.apply(
                Operation.model_validate({"action": "correct", "row_id": a, "label": label})
            )
    assert review.apply(Operation(action="correct", row_id=c, label="non_toxic")).pending == [b, a]
    for _ in range(MAX_SESSIONS - 1):
        sessions.create([p])
    with pytest.raises(OverflowError):
        sessions.create([p])
    review.updated -= TTL
    with pytest.raises(KeyError):
        sessions.get(key)
    assert sessions.create([p]) != key


def test_csv_lifecycle(
    local_models: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("SPAMSHIELD_DATABASE_URL", raising=False)

    async def run() -> None:
        async with client() as http:
            assert (
                await http.post(URL, headers=HEAD, content=b"x" * (MAX_FILE + 1))
            ).status_code == 413
            invalid = await http.post(URL, headers=HEAD, content=f"text\n{MARKER},extra")
            assert invalid.status_code == 422 and MARKER not in invalid.text
            imports = [await http.post(URL, headers=HEAD, content=CSV) for _ in range(2)]
            assert all(i.status_code == 200 and MARKER not in i.text for i in imports)
            left, right = ({"X-Review-Session": i.json()["session"]} for i in imports)
            original = imports[0].json()["state"]
            rows = original["rows"]
            a, b, c = (row["row_id"] for row in rows)
            assert len({a, b, c}) == 3 and rows[0]["prediction"] == rows[1]["prediction"]
            assert not set(original["pending"]) & set(imports[1].json()["state"]["pending"])
            accept = {"action": "accept", "row_id": a}
            post = "/review/action"
            assert (await http.post(post, headers=right, json=accept)).status_code == 409
            assert (await http.post(post, headers=left, json={"action": "undo"})).status_code == 409
            label = "ham" if rows[1]["prediction"]["label"] == "spam" else "spam"
            for op in [
                accept,
                {"action": "correct", "row_id": b, "label": label},
                {"action": "skip", "row_id": c},
            ]:
                response = await http.post(post, headers=left, json=op)
                assert response.status_code == 200
            assert not response.json()["pending"]
            assert (await http.post(post, headers=left, json=accept)).status_code == 409
            assert (await http.post(post, headers=left, json={"action": "undo"})).json()[
                "pending"
            ] == [c]

            async def export(name: str) -> list[dict[str, str]]:
                output = await http.get("/review/export/" + name, headers=left)
                assert output.status_code == 200 and output.headers["cache-control"] == "no-store"
                assert all(x not in output.text for x in [MARKER, "=8+8", "@id", "blossom", "kite"])
                data = list(csv.DictReader(output.text.splitlines()))
                assert all(
                    not value.startswith(("=", "+", "-", "@"))
                    for row in data
                    for value in row.values()
                )
                return data

            scores = sorted(await export("scores.csv"), key=lambda row: row["score"])
            decisions = {row["row_id"]: row for row in reversed(await export("decisions.csv"))}
            assert len(scores) == len(decisions) == 3
            for row in scores:
                other = decisions[row["row_id"]]
                assert all(row[field] == other[field] for field in row.keys() & other.keys())
                assert row["row_id"] == rows[int(row["row_number"]) - 1]["row_id"]
            assert [decisions[k]["action"] for k in (a, b, c)] == ["accept", "correct", "pending"]
            assert decisions[b]["reviewed_label"] == label
            keys = left | {"X-Review-Key": uuid.uuid4().hex}
            assert (
                await http.post("/review/save", headers=keys, json={"consent": True})
            ).status_code == 503
            assert (
                await http.post(post, headers=left, json={"action": "reset"})
            ).json() == original
            assert (await http.delete("/review", headers=left)).status_code == 204
            assert (await http.get("/review", headers=left)).status_code == 404
            assert (await http.get("/review", headers=right)).json() == imports[1].json()["state"]

    asyncio.run(run())
    assert MARKER not in caplog.text
