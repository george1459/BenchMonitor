"""Connectivity and privilege checks for BenchMonitor database roles."""
from __future__ import annotations

import pytest
import psycopg2
from psycopg2 import OperationalError
from sqlalchemy.engine import make_url

from benchmonitor.db import READ_DATABASE_URL, WRITE_DATABASE_URL


def _connect(dsn: str):
    url = make_url(dsn)
    try:
        conn = psycopg2.connect(
            dbname=url.database,
            user=url.username,
            password=url.password,
            host=url.host or "localhost",
            port=url.port or 5432,
        )
        conn.autocommit = True
        return conn
    except OperationalError as exc:
        pytest.fail(f"Could not connect using DSN {dsn!r}: {exc}")


def test_read_role_can_select_runs():
    conn = _connect(READ_DATABASE_URL)
    cur = conn.cursor()
    cur.execute("SELECT current_user")
    user = cur.fetchone()[0]
    assert user, "current_user returned empty string"

    cur.execute("SELECT to_regclass('public.runs')")
    table = cur.fetchone()[0]
    if table is None:
        pytest.skip("Table public.runs does not exist yet")

    cur.execute("SELECT has_table_privilege(current_user, 'public.runs', 'SELECT')")
    allowed = cur.fetchone()[0]
    cur.close()
    conn.close()
    assert allowed, f"Role {user} lacks SELECT privilege on public.runs"


def test_write_role_can_insert_runs():
    conn = _connect(WRITE_DATABASE_URL)
    cur = conn.cursor()
    cur.execute("SELECT current_user")
    user = cur.fetchone()[0]
    assert user, "current_user returned empty string"

    cur.execute("SELECT to_regclass('public.runs')")
    table = cur.fetchone()[0]
    if table is None:
        pytest.skip("Table public.runs does not exist yet")

    cur.execute("SELECT has_table_privilege(current_user, 'public.runs', 'INSERT')")
    allowed = cur.fetchone()[0]
    cur.close()
    conn.close()
    assert allowed, f"Role {user} lacks INSERT privilege on public.runs"
