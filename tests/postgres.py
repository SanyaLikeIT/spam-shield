"""Explicit integration suite. Always starts an isolated, socket-only PostgreSQL cluster."""

import asyncio
import os
import subprocess
import tempfile
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from test_api import client

from spamshield.database import connect, migrate, sync_results


@pytest.fixture
def postgres(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    location = (
        os.getenv("PG_BIN") or subprocess.check_output(["pg_config", "--bindir"], text=True).strip()
    )
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="shield-") as directory:
        root = Path(directory)
        data = str(root / "cluster")
        ctl = [str(Path(location) / "pg_ctl"), "-D", data, "-w"]
        subprocess.run(
            [
                str(Path(location) / "initdb"),
                "-D",
                data,
                "--auth-local=peer",
                "--auth-host=reject",
                "--encoding=UTF8",
                "--locale=C",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                *ctl,
                "-l",
                str(root / "log"),
                "-o",
                f"-k {root} -c listen_addresses='' -p 54886",
                "start",
            ],
            check=True,
        )
        try:
            monkeypatch.setenv("SPAMSHIELD_DATABASE_URL", f"host={root} port=54886 dbname=postgres")
            migrate()
            migrate()
            yield
        finally:
            subprocess.run([*ctl, "stop", "-m", "fast"], check=True)


def test_persistence(postgres: None, local_models: Path) -> None:
    def stored() -> list[tuple[object, ...]]:
        with connect() as db:
            return db.execute("SELECT * FROM spamshield.decisions").fetchall()

    async def run() -> None:
        async with client() as http:
            imported = await http.post(
                "/review/import?model=test_nb&device=cpu&language=en&task=sms",
                content=b"id,text\n=private_id,blue kite private_body\n2,orange blossom\n",
                headers={"Content-Type": "text/csv"},
            )
            result = imported.json()
            session = {"X-Review-Session": result["session"]}
            row = result["state"]["rows"][0]["row_id"]
            action = await http.post(
                "/review/action", headers=session, json={"action": "accept", "row_id": row}
            )
            assert action.status_code == 200
            a, b = ({"X-Review-Key": uuid.uuid4().hex} for _ in range(2))
            assert (
                await http.post("/review/save", headers=session | a, json={"consent": False})
            ).status_code == 403
            assert not stored()
            for key in (a, b):
                saved = await http.post(
                    "/review/save", headers=session | key, json={"consent": True}
                )
                assert saved.json() == {"saved": 1}
            assert (
                await http.post("/review/save", headers=session | a, json={"consent": True})
            ).status_code == 409
            contents = stored()
            assert len(contents) == 2 and all(r[6] == "accept" for r in contents)
            for value in [
                "private_body",
                "private_id",
                row,
                *a.values(),
                *b.values(),
                *session.values(),
            ]:
                assert value not in str(contents)
            assert (await http.delete("/review", headers=session)).status_code == 204
            for key, remaining in [(a, 1), (b, 0)]:
                assert (await http.delete("/review/saved", headers=key)).json() == {"deleted": 1}
                assert (await http.delete("/review/saved", headers=key)).json() == {"deleted": 0}
                assert len(stored()) == remaining

    asyncio.run(run())
    with connect() as db:
        db.execute("UPDATE spamshield.migrations SET checksum = 'changed' WHERE version=1")
    with pytest.raises(ValueError, match="Incompatible"):
        migrate()


def test_research_sync(postgres: None) -> None:
    sync_results()
    sync_results()
    with connect() as db:
        counts = db.execute(
            "SELECT (SELECT count(*) FROM spamshield.runs),"
            "(SELECT count(*) FROM spamshield.models),"
            "(SELECT count(*) FROM spamshield.aggregates)"
        ).fetchone()
        print("Runs, models, aggregates", counts)
        assert counts and counts[0] == 6 and counts[1] and counts[2]
