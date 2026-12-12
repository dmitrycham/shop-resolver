import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_SECRET_PREFIXES = ("sk-", "pk-lf-", "sk-lf-", "AIza")

REQUIRED_DOCKERIGNORE_ENTRIES = {
    ".git",
    ".venv",
    ".env",
    ".agents",
    ".pipeline",
    "AGENTS.md",
    "tests",
}


def _extract_service_block(compose_text: str, service_name: str) -> str:
    """Return the indented YAML block for a top-level compose service."""
    lines = compose_text.splitlines()
    start_idx: int | None = None
    for idx, line in enumerate(lines):
        if line == f"  {service_name}:":
            start_idx = idx + 1
            break
    assert start_idx is not None, f"Service '{service_name}' not found in docker-compose.yml"

    block_lines: list[str] = []
    for line in lines[start_idx:]:
        if line and not line.startswith("    "):
            break
        block_lines.append(line)
    return "\n".join(block_lines)


@pytest.mark.parametrize("filename", ["Dockerfile", ".dockerignore", "docker-compose.yml"])
def test_container_files_exist(filename: str) -> None:
    assert (REPO_ROOT / filename).is_file(), f"Missing container config file: {filename}"


def test_docker_compose_postgres_service_config() -> None:
    compose_text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    postgres_block = _extract_service_block(compose_text, "postgres")

    assert "image: pgvector/pgvector:pg16" in postgres_block
    assert "healthcheck:" in postgres_block
    assert "pg_isready" in postgres_block
    assert re.search(
        r'(?m)^\s*-\s*["\']?127\.0\.0\.1:\$\{POSTGRES_PORT:-5434\}:5432["\']?\s*$',
        postgres_block,
    )
    assert not re.search(
        r'(?m)^\s*-\s*["\']?(?:0\.0\.0\.0:)?(?:\$\{POSTGRES_PORT:-5434\}|5432|5434):5432["\']?\s*$',
        postgres_block,
    )
    assert "postgres_data:/var/lib/postgresql/data" in postgres_block
    assert re.search(r"(?m)^volumes:\s*\n\s+postgres_data:", compose_text)


def test_docker_compose_app_service_config() -> None:
    compose_text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    app_block = _extract_service_block(compose_text, "app")

    assert "build: ." in app_block
    assert "env_file:" in app_block
    assert "path: .env" in app_block
    assert "required: false" in app_block
    assert "depends_on:" in app_block
    assert "postgres:" in app_block
    assert "condition: service_healthy" in app_block
    assert "DATABASE_URL:" in app_block
    assert "@postgres:5432/" in app_block
    assert '"8000:8000"' in app_block or "8000:8000" in app_block


def test_docker_compose_has_no_secret_like_prefixes() -> None:
    compose_text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    for prefix in FORBIDDEN_SECRET_PREFIXES:
        assert prefix not in compose_text


def test_dockerfile_uses_supported_python_non_root_user_and_uvicorn() -> None:
    dockerfile_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "FROM python:3.13-slim" in dockerfile_text
    assert "uv sync --frozen --no-dev" in dockerfile_text
    assert re.search(r"(?m)^USER\s+(?!root\b)\S+", dockerfile_text)
    assert "EXPOSE 8000" in dockerfile_text
    assert "uvicorn" in dockerfile_text
    assert "app.main:app" in dockerfile_text


def test_dockerfile_copies_alembic_files_before_non_root_user() -> None:
    dockerfile_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")

    alembic_ini_match = re.search(r"(?m)^COPY\s+alembic\.ini\s+", dockerfile_text)
    alembic_dir_match = re.search(r"(?m)^COPY\s+alembic/?\s+", dockerfile_text)
    user_match = re.search(r"(?m)^USER\s+(?!root\b)\S+", dockerfile_text)

    assert alembic_ini_match is not None, "Dockerfile must copy alembic.ini"
    assert alembic_dir_match is not None, "Dockerfile must copy alembic/ directory"
    assert user_match is not None, "Dockerfile must switch to a non-root USER"
    assert alembic_ini_match.start() < user_match.start()
    assert alembic_dir_match.start() < user_match.start()


def test_dockerignore_excludes_sensitive_and_dev_paths() -> None:
    entries = {
        line.strip()
        for line in (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    missing = REQUIRED_DOCKERIGNORE_ENTRIES - entries
    assert not missing, f".dockerignore is missing entries: {sorted(missing)}"
