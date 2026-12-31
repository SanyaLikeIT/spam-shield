"""Optional PostgreSQL metadata. Storage accepts no message content or input identifiers."""

import os
import sys
from typing import LiteralString

import psycopg

from .records import fingerprint
from .review import Row

MIGRATIONS: tuple[LiteralString, ...] = (
    """
    CREATE TABLE spamshield.runs (
        id text PRIMARY KEY, task text NOT NULL, stage text NOT NULL,
        registry text REFERENCES spamshield.runs(id)
    );
    CREATE TABLE spamshield.models (
        registry text REFERENCES spamshield.runs(id), name text,
        version text NOT NULL, source_run text NOT NULL,
        PRIMARY KEY (registry, name)
    );
    CREATE TABLE spamshield.aggregates (
        run_id text REFERENCES spamshield.runs(id), metric text,
        value double precision NOT NULL, PRIMARY KEY (run_id, metric)
    );
    """,
    """
    CREATE TABLE spamshield.decisions (
        deletion_digest text, position integer, task text NOT NULL,
        language text NOT NULL, model_version text NOT NULL, policy_version text NOT NULL,
        action text NOT NULL CHECK (action IN ('accept','correct','skip')),
        label text CHECK (label IN ('ham','spam','toxic','non_toxic')),
        CHECK ((action = 'skip') = (label IS NULL)),
        PRIMARY KEY (deletion_digest, position)
    );
    """,
)


def connect() -> psycopg.Connection[tuple[object, ...]]:
    url = os.getenv("SPAMSHIELD_DATABASE_URL")
    if not url:
        raise psycopg.OperationalError("Database not configured")
    return psycopg.connect(url, connect_timeout=4, options="-c statement_timeout=8000")


def migrate() -> None:
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(42174005)")
        db.execute("CREATE SCHEMA IF NOT EXISTS spamshield")
        db.execute(
            "CREATE TABLE IF NOT EXISTS spamshield.migrations "
            "(version integer PRIMARY KEY, checksum text NOT NULL)"
        )
        applied = db.execute(
            "SELECT version, checksum FROM spamshield.migrations ORDER BY version"
        ).fetchall()
        expected = [(i, fingerprint(sql)) for i, sql in enumerate(MIGRATIONS, 1)]
        if applied != expected[: len(applied)]:
            raise ValueError("Incompatible database migrations")
        for version, checksum in expected[len(applied) :]:
            db.execute(MIGRATIONS[version - 1])
            db.execute("INSERT INTO spamshield.migrations VALUES (%s,%s)", (version, checksum))


def sync_results() -> None:
    from .api import aggregate
    from .partitions import TASKS
    from .registry import current

    with connect() as db, db.cursor() as cur:
        for task in TASKS:
            catalog, folder = current(task)
            report = aggregate(task)
            cur.execute(
                "INSERT INTO spamshield.runs VALUES (%s,%s,'registry',NULL),"
                "(%s,%s,'benchmark',%s) ON CONFLICT DO NOTHING",
                (folder.name, task, report.run, task, folder.name),
            )
            cur.executemany(
                "INSERT INTO spamshield.models VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                [(folder.name, m.name, m.version, m.source) for m in catalog.models],
            )
            cur.executemany(
                "INSERT INTO spamshield.aggregates VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                [(report.run, k, v) for k, v in report.metrics.items()],
            )


def persist(key: str, rows: list[Row]) -> int:
    digest = fingerprint(key)
    decided = [row for row in rows if row.action]
    if not decided:
        raise ValueError("Nothing reviewed")
    with connect() as db, db.cursor() as cur:
        cur.executemany(
            "INSERT INTO spamshield.decisions VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
            [
                (
                    digest,
                    i,
                    row.prediction.task,
                    row.prediction.language,
                    row.prediction.version,
                    row.prediction.policy_version,
                    row.action,
                    row.reviewed_label,
                )
                for i, row in enumerate(decided, 1)
            ],
        )
    return len(decided)


def erase(key: str) -> int:
    with connect() as db:
        return db.execute(
            "DELETE FROM spamshield.decisions WHERE deletion_digest=%s", (fingerprint(key),)
        ).rowcount


if __name__ == "__main__":
    try:
        {"migrate": migrate, "sync-results": sync_results}[sys.argv[1]]()
    except psycopg.Error:
        sys.exit("PostgreSQL operation failed. Check the local database and migrations.")
