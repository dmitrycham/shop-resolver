from collections.abc import Generator

from sqlalchemy.orm import Session

from app.ai.checkpointer import get_checkpointer
from app.db.session import SessionLocal
from app.repositories.health import HealthRepository
from app.repositories.order import OrderRepository
from app.repositories.product import ProductRepository
from app.repositories.ticket import TicketRepository
from app.services.chat import ConversationHistoryService
from app.services.health import HealthService
from app.services.order import OrderService
from app.services.product import ProductService
from app.services.ticket import TicketService

__all__ = [
    "get_conversation_history_service",
    "get_db",
    "get_health_service",
    "get_order_service",
    "get_product_service",
    "get_ticket_service",
]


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


def get_product_service() -> ProductService:
    """Build the product catalog service wired to the default session factory."""
    return ProductService(repository=ProductRepository(session_factory=SessionLocal))


def get_order_service() -> OrderService:
    """Build the order lookup service wired to the default session factory."""
    return OrderService(repository=OrderRepository(session_factory=SessionLocal))


def get_ticket_service() -> TicketService:
    """Build the support ticket service wired to the default session factory."""
    return TicketService(repository=TicketRepository(session_factory=SessionLocal))


def get_conversation_history_service() -> ConversationHistoryService:
    """Build the conversation history service wired to the default checkpointer factory."""
    return ConversationHistoryService(checkpointer_factory=get_checkpointer)
