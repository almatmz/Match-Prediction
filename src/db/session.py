"""SQLAlchemy 2.0 engine and transactional session boundaries."""

from functools import lru_cache
from collections.abc import Iterator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.config import get_settings


@lru_cache
def engine() -> Engine:
    """Create a pooled engine lazily, so importing modules does not open a DB."""
    return create_engine(get_settings().db_url, pool_pre_ping=True, pool_recycle=1800)


def session_factory() -> sessionmaker[Session]:
    """Sessions must be used with begin() or an explicit rollback boundary."""
    return sessionmaker(engine(), expire_on_commit=False)


def get_session() -> Iterator[Session]:
    """FastAPI dependency: read session, automatic close on errors."""
    with session_factory()() as session:
        yield session
