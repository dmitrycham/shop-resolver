import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

if __name__ == "__main__":
    _REPO_ROOT = str(Path(__file__).resolve().parent.parent)
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

from app.db.seed import seed_database  # noqa: E402
from app.db.session import DatabaseConfigurationError  # noqa: E402

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for database seeding."""
    return argparse.ArgumentParser(
        description=(
            "Idempotently seed Shop Resolver Electronics catalog products and customer orders "
            "into PostgreSQL without overwriting existing rows."
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the database seed CLI and return a process exit code."""
    parser = build_parser()
    parser.parse_args(argv)

    try:
        summary = seed_database()
    except (DatabaseConfigurationError, ValueError) as exc:
        print(f"Database seeding failed: {exc}", file=sys.stderr)
        return 1
    except SQLAlchemyError as exc:
        print(
            f"Database seeding failed ({type(exc).__name__}). "
            "Check DATABASE_URL and verify PostgreSQL is reachable with migrations applied.",
            file=sys.stderr,
        )
        return 1

    print(
        "Database seed complete: "
        f"products (inserted={summary.products_inserted}, "
        f"skipped={summary.products_skipped}, "
        f"total={summary.products_total}), "
        f"orders (inserted={summary.orders_inserted}, "
        f"skipped={summary.orders_skipped}, "
        f"total={summary.orders_total})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
