from collections.abc import Callable

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db.session import SessionLocal


class HealthRepository:
    """Data access layer for verifying database connectivity."""

    def __init__(self, session_factory: Callable[[], Session] = SessionLocal) -> None:
        self._session_factory = session_factory

    def ping(self) -> None:
        """Execute a lightweight query to verify live database connectivity."""
        with self._session_factory() as session:
            session.execute(text("SELECT 1"))
