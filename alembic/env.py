from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from app.core.config import settings
from app.db.models import Base
from app.db.session import DatabaseConfigurationError

target_metadata = Base.metadata


def get_database_url() -> str:
    """Return the configured database URL from application settings."""
    raw_url = settings.database_url
    url = raw_url.strip() if raw_url is not None else ""
    if not url:
        raise DatabaseConfigurationError("DATABASE_URL is not configured")
    return url


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url = get_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    url = get_database_url()
    connectable = create_engine(url, poolclass=pool.NullPool)

    try:
        with connectable.connect() as connection:
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
            )

            with context.begin_transaction():
                context.run_migrations()
    finally:
        connectable.dispose()


def _has_active_context() -> bool:
    """Return True when env.py is running inside an active Alembic EnvironmentContext."""
    try:
        _ = context.config
    except (AttributeError, NameError):
        return False
    return True


if _has_active_context():
    config = context.config
    if config.config_file_name is not None:
        fileConfig(config.config_file_name)

    if context.is_offline_mode():
        run_migrations_offline()
    else:
        run_migrations_online()
