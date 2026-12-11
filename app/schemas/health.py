from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Response payload for the liveness and database health check endpoint."""

    status: Literal["ok", "error"]
    db: Literal["connected", "disconnected"]
