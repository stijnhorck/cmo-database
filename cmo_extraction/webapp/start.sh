#!/bin/bash
# Render free-tier instances have no persistent disk: the filesystem is reset
# on every restart/deploy. So instead of a one-time manual upload, we fetch
# the database from the project's GitHub Release on every boot, skipping the
# download if it's somehow already there (e.g. on a paid plan with a disk).
set -e

DB_PATH="cmo_extraction/db/cmo_store.sqlite"
DB_URL="https://github.com/stijnhorck/cmo-databse/releases/latest/download/cmo_store.sqlite"

mkdir -p "$(dirname "$DB_PATH")"

if [ ! -f "$DB_PATH" ]; then
  echo "Database not found locally -- downloading from $DB_URL ..."
  curl -L -f -o "$DB_PATH" "$DB_URL"
  echo "Database downloaded ($(du -h "$DB_PATH" | cut -f1))."
else
  echo "Database already present, skipping download."
fi

exec gunicorn --chdir cmo_extraction/webapp app:app
