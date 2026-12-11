import logging

from sqlalchemy.exc import SQLAlchemyError

from app.db.session import DatabaseConfigurationError
from app.repositories.health import HealthRepository
from app.schemas.health import HealthResponse

logger = logging.getLogger(__name__)


class HealthService:
    """HTTP-agnostic service that checks application and database health."""

    def __init__(self, repository: HealthRepository) -> None:
        self._repository = repository

    def check_health(self) -> HealthResponse:
        """Return database connectivity status without exposing internal details."""
        try:
            self._repository.ping()
        except (SQLAlchemyError, DatabaseConfigurationError) as exc:
            logger.warning("Database health check failed (%s)", type(exc).__name__)
            return HealthResponse(status="error", db="disconnected")
        return HealthResponse(status="ok", db="connected")
