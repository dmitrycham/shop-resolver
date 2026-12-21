from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse

from app.ai.checkpointer import close_checkpointer, initialize_checkpointer
from app.ai.observability import initialize_langfuse, shutdown_langfuse
from app.api.v1.chat import router as chat_router
from app.api.v1.health import router as health_router
from app.api.v1.tickets import router as tickets_router
from app.db.session import dispose_engine

__all__ = [
    "INDEX_HTML_PATH",
    "STATIC_DIR",
    "app",
    "create_app",
    "lifespan",
]

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"
_UI_RESPONSE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-cache",
    "X-Content-Type-Options": "nosniff",
}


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


def create_app(*, index_html_path: Path | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    application = FastAPI(
        title="Shop Resolver AI",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.include_router(health_router)
    application.include_router(tickets_router)
    application.include_router(chat_router)

    @application.get("/", include_in_schema=False)
    def serve_demo_ui() -> FileResponse:
        target = index_html_path if index_html_path is not None else INDEX_HTML_PATH
        if not target.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Demo UI asset is unavailable.",
            )
        return FileResponse(
            path=target,
            media_type="text/html; charset=utf-8",
            headers=_UI_RESPONSE_HEADERS,
        )

    return application


app = create_app()
