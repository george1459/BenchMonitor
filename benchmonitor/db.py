"""Database utilities for BenchMonitor web services."""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

DEFAULT_WRITE_DSN = "postgresql+psycopg2://creator_role:creator_role@localhost/benchmonitor"
DEFAULT_READ_DSN = "postgresql+psycopg2://select_user:select_user@localhost/benchmonitor"


def _build_engine(url: str) -> Engine:
    return create_engine(url, pool_pre_ping=True, future=True)


WRITE_DATABASE_URL = os.getenv("BENCHMONITOR_DB_WRITE_URL", DEFAULT_WRITE_DSN)
READ_DATABASE_URL = os.getenv("BENCHMONITOR_DB_READ_URL", DEFAULT_READ_DSN)

engine_write = _build_engine(WRITE_DATABASE_URL)
engine_read = _build_engine(READ_DATABASE_URL)

SessionLocalWrite = sessionmaker(bind=engine_write, autoflush=False, future=True)
SessionLocalRead = sessionmaker(bind=engine_read, autoflush=False, future=True)


@contextmanager
def get_session(write: bool = False) -> Iterator[Session]:
    """Context manager that yields a SQLAlchemy session.

    Args:
        write: When True, yields a session bound to the write-capable engine.
               Otherwise uses the read-only engine suitable for GET handlers.
    """
    factory = SessionLocalWrite if write else SessionLocalRead
    session = factory()
    try:
        yield session
        if write:
            session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
