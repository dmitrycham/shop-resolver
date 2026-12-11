from threading import RLock

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings


class Base(DeclarativeBase):
    """Base class for SQLAlchemy ORM models."""


class DatabaseConfigurationError(RuntimeError):
    """Raised when the database connection configuration is missing or invalid."""


_lock = RLock()
_engine: Engine | None = None
_engine_url: str | None = None
_session_factory: sessionmaker[Session] | None = None
_session_factory_engine: Engine | None = None


def get_engine() -> Engine:
    """Return a lazily initialized SQLAlchemy engine for the configured database URL."""
    global _engine, _engine_url, _session_factory, _session_factory_engine

    with _lock:
        raw_url = settings.database_url
        url = raw_url.strip() if raw_url is not None else ""
        if not url:
            raise DatabaseConfigurationError("DATABASE_URL is not configured")

        if _engine is not None and _engine_url == url:
            return _engine

        new_engine = create_engine(url, pool_pre_ping=True)
        if _engine is not None:
            _engine.dispose()

        _engine = new_engine
        _engine_url = url
        _session_factory = None
        _session_factory_engine = None
        return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return a sessionmaker bound to the active SQLAlchemy engine."""
    global _session_factory, _session_factory_engine

    with _lock:
        engine = get_engine()
        if _session_factory is None or _session_factory_engine is not engine:
            _session_factory = sessionmaker(
                bind=engine,
                autocommit=False,
                autoflush=False,
                expire_on_commit=False,
            )
            _session_factory_engine = engine
        return _session_factory


def SessionLocal() -> Session:
    """Create a new synchronous SQLAlchemy Session."""
    return get_session_factory()()


def dispose_engine() -> None:
    """Dispose the cached SQLAlchemy engine and reset session factory state."""
    global _engine, _engine_url, _session_factory, _session_factory_engine

    with _lock:
        if _engine is not None:
            _engine.dispose()
        _engine = None
        _engine_url = None
        _session_factory = None
        _session_factory_engine = None
