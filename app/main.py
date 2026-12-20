from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.ai.checkpointer import close_checkpointer, initialize_checkpointer
from app.ai.observability import initialize_langfuse, shutdown_langfuse
from app.api.v1.chat import router as chat_router
from app.api.v1.health import router as health_router
from app.api.v1.tickets import router as tickets_router
from app.db.session import dispose_engine


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and shutdown lifecycle."""
    initialize_checkpointer()
    initialize_langfuse()
    try:
        yield
    finally:
        try:
            shutdown_langfuse()
        finally:
            try:
                close_checkpointer()
            finally:
                dispose_engine()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    application = FastAPI(
        title="Shop Resolver AI",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.include_router(health_router)
    application.include_router(tickets_router)
    application.include_router(chat_router)
    return application


app = create_app()
