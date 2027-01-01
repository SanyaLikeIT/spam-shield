#!/usr/bin/env bash
set -euo pipefail
export PGHOST=/var/run/postgresql
if [[ ! -s "$PGDATA/PG_VERSION" ]]; then
  initdb -D "$PGDATA" --locale=C --encoding=UTF8 --auth-host=reject --auth-local=peer
fi
# Set up the database on a private socket before exposing the shared socket.
bootstrap=$(mktemp -d)
pg_ctl -D "$PGDATA" -o "-c listen_addresses='' -k $bootstrap" -w start
trap 'pg_ctl -D "$PGDATA" -w -m fast stop' EXIT
if [[ "$(psql -h "$bootstrap" -Atc "SELECT 1 FROM pg_roles WHERE rolname='spamshield'")" != 1 ]]; then
  createuser -h "$bootstrap" --no-superuser --no-createdb --no-createrole spamshield
fi
if [[ "$(psql -h "$bootstrap" -Atc "SELECT 1 FROM pg_database WHERE datname='spamshield'")" != 1 ]]; then
  createdb -h "$bootstrap" -O spamshield spamshield
fi
pg_ctl -D "$PGDATA" -w -m fast stop
trap - EXIT
rmdir "$bootstrap"
exec postgres -D "$PGDATA" -c listen_addresses='' -k "$PGHOST"
