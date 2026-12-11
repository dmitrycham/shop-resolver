# Repository Engineering Guidelines

These conventions apply across all tickets and mirror `docs/SPEC.md` Section 7.

## Strict Layer Separation
- Follow the `api/` -> `services/` -> `repositories/` dependency direction.
- API routers (`app/api/`) must not contain raw SQL or direct LLM calls.
- Services (`app/services/`) must remain HTTP-agnostic.
- Repositories (`app/repositories/`) handle database access only.

## Configuration Management
- Never hardcode API keys, database URLs, or model names.
- Always load configuration values via `app.core.config.settings`.

## Typing & Code Style
- Annotate all functions with Python 3.12+ type hints.
- All changes must pass:
  - `uv run ruff check .`
  - `uv run ruff format --check .`
  - `uv run mypy app`

## Database Migrations
- Any change to `app/db/models.py` must include an Alembic migration verified with `alembic upgrade head`.

## Ticket Isolation
- Implement one ticket per logical commit/PR with a green test suite (`uv run pytest`).
- Avoid modifying unrelated modules unless explicitly required.
