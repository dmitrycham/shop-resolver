from collections.abc import Generator

from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.repositories.health import HealthRepository
from app.services.health import HealthService


def get_db() -> Generator[Session, None, None]:
    """Provide a request-scoped synchronous SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_health_service() -> HealthService:
    """Build the health check service wired to the default session factory."""
    return HealthService(repository=HealthRepository(session_factory=SessionLocal))
